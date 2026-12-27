from __future__ import annotations
from pathlib import Path
import sys
import math
from sim.attribution import midpoint
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.loss_attribution import cycle
from sim.trader_outcomes import outcomes
from forward_cases import market_tape
from late_assessment import SOURCE, DESK, KEY, BASE, TIMES, STOP, DESIGN, verify, HOUR
from decision_clock import write_table, bjt


def analyze(stop, anchors):
    trial = read(SOURCE / "trial.json")
    paths, funding = market_tape(SOURCE, trial, stop)
    comparison = []
    details = []
    sources = {str(SOURCE / "trial.json"): digest(SOURCE / "trial.json")}
    info = {}
    for key in trial["versions"]:
        location = SOURCE / key
        info[key] = read(location / "paper.json"), cycle(location, None)
    for t in anchors:
        context = verify(t)
        record = BASE / f"plans/{t}.json"
        sources[str(record)] = digest(record)
        planned = read(DESK / f"plans/{t}.json")
        src = SOURCE / f"events/{t}/market.json"
        trade = read(src)["entries"]
        sources[str(src)] = digest(src)
        previous = read(SOURCE / f"events/{t - HOUR}/before.json")
        baseline = read(SOURCE / f"events/{t}/before.json")
        for moment in range(t, stop + 1, HOUR):
            directory = SOURCE / "events" / str(moment)
            for f in ["before.json"] + (
                ["funding.json", "market.json", "decision.json"] if moment < stop else []
            ):
                sources[str(directory / f)] = digest(directory / f)
        for uid, signal in context["entries"].items():
            folder = SOURCE / uid
            state, events = info[uid]
            spec = planned["plans"]["forward." + uid]
            assert not any(
                v["allocation"]["scheduled"] for v in state["forecasts"] if t <= v["boundary"] < stop
            )
            units = signal["units"]
            before = math.fsum(q * (midpoint(baseline[k]) - midpoint(previous[k])) for k, q in units.items())
            wait = signal["mark"]
            last = before - wait if wait is not None else None
            timing = [
                (r["time"] - t * 1000, r["time"] - r["book"]["E"])
                for s, r in trade.items()
                if abs(units[s]) > 1e-10
            ]
            delay = max((u for u, v in timing), default=None)
            transport = max((v for u, v in timing), default=None)
            sign = math.copysign(1, signal["net"])
            unfavorable = sum((midpoint(baseline[k]) - midpoint(previous[k])) * sign < 0 for k in units)
            flags = [int(a) for a in signal["actions"]]
            chosen = flags[4]
            prefix = [bjt(t), context["history"], uid, int(signal["signal"])]
            details.append(
                [
                    *prefix,
                    signal["net"],
                    signal["against"],
                    unfavorable,
                    wait,
                    before,
                    last,
                    context["snapshot"],
                    context["lag"],
                    context["age"],
                    spec["scene"]["cutoff"],
                    planned["issued_ms"],
                    context["issued"],
                    delay,
                    transport,
                    *flags[1:],
                ]
            )
            if stop == t:
                continue
            for end in sorted({t + HOUR, stop}):
                options = outcomes(
                    folder, SOURCE, SOURCE.parent / "post-depth", state, events, spec, end, funding
                )
                assert options and "scheduled" in options
                original = options["scheduled"]
                calculate = options.get("half") if signal["signal"] else original
                if calculate is None:
                    comparison.append([*prefix, bjt(end), (end - t) // HOUR, 0] + [None] * 15)
                    continue
                acts = [calculate if z else original for z in flags]
                keep, direct, market, own, combined = acts
                benefit = combined["net"] - direct["net"]
                dd = combined["drawdown"] - direct["drawdown"]
                after = math.fsum(v * (paths[k][str(end)] - paths[k][str(t)]) for k, v in units.items())
                ok = int(
                    benefit > 1e-7
                    and combined["delta"] > 1e-7
                    and dd <= 1.0e-8
                    and combined["drawdown"] <= keep["drawdown"] + 1.0e-8
                )
                if not chosen:
                    assert abs(combined["delta"]) < 1e-7
                comparison.append(
                    [
                        *prefix,
                        bjt(end),
                        (end - t) // HOUR,
                        1,
                        after,
                        *[v["net"] for v in acts],
                        benefit,
                        combined["delta"],
                        dd,
                        direct["fees"] - keep["fees"],
                        direct["orders"] - keep["orders"],
                        direct["change_loss"],
                        direct["foregone"],
                        ok,
                        int(flags[1] != chosen),
                    ]
                )
    return details, comparison, sources


def main(stop):
    assert stop in [*TIMES, STOP]
    anchors = [t for t in TIMES if t <= stop]
    pretty, compare, sources = analyze(stop, anchors)
    assert len(pretty) == 18 * len(anchors)
    assert len(compare) == 18 * sum(min(2, (stop - x) // 3600) for x in anchors)
    folder = BASE / str(stop)
    folder.mkdir(parents=True, exist_ok=True)
    proof = dict(
        [
            write_table(
                folder,
                "timing",
                "执行北京时间 判断来源 账户 原警告 净持仓 提前反向数 整点反向数 提前估值损益 整点前估值损益 后段新增 采样时刻毫秒 报价接收时间差上界毫秒 最早接收至汇总毫秒 原信号行情截止秒 原判断毫秒 复查登记毫秒 最迟成交盘口距整点毫秒 执行盘口时间差上界毫秒 直接减仓 范围支持 持仓支持 两者支持",
                pretty,
            ),
            write_table(
                folder,
                "effects",
                "执行北京时间 判断来源 账户 原警告 结束北京时间 小时 可执行 原持仓中间价损益 维持净收益 直接减半净收益 按涨跌分布确认净收益 按当前仓位确认净收益 双确认净收益 相对直接增量 相对维持增量 相对直接的回撤差额 直接减仓手续费差 直接减仓笔数差 直接减仓减亏 直接减仓少赚 通过 处理有变",
                compare,
            ),
        ]
    )
    rows = [r for r in compare if r[5] == 1]
    assert len(rows) == 18 * len([t for t in TIMES if t < stop])
    count = sum(r[3] for r in rows)
    misses = sum(not r[6] for r in compare)
    screened = sum(bool(r[21]) for r in rows)
    frozen(
        folder / "verified.json",
        dict(
            until=stop,
            plan=KEY,
            program=digest(Path(__file__)),
            seen=sources,
            tables=proof,
            observed=len(rows),
            triggered=count,
            changed=screened,
            missing=misses,
            cases=len(compare),
            note=DESIGN["exclusion"],
        ),
    )
    print(bjt(stop), len(pretty), len(compare), count, screened, misses)
    print(
        [
            (r[0], r[2], r[5], round(r[13], 4), round(r[14], 4))
            for r in compare
            if r[2] == "ridge-short" and r[6]
        ]
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
