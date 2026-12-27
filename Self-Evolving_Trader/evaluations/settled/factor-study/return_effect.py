from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import math
from sim.attribution import account, midpoint
from sim.group_ledger import read, frozen, advance
from sim.regime_observation import digest
from continuous_advice import initialize, process, apply, BEGIN, END, SOURCE, HOUR
from return_context import B, DIR, PRIOR, KEY, SPEC, DESIGN
from decision_archive import table
from decision_clock import bjt, write_table

METHODS = ("保持减仓后数量", "恢复一次并保留", "按已登记规则持续评估")


def roll(stop):
    assert stop in [B, B + HOUR, END] and digest(DESIGN) == KEY
    checked = read(DIR / "proof.json")
    assert checked["design"] == KEY and checked["program"] == digest(
        Path(__file__).with_name("return_context.py")
    )
    assert all(digest(DIR / f) == v for f, v in checked["tables"].items())
    plans = read(PRIOR / f"issued/{B}.json")
    assert plans["published"] <= read(DESIGN)["issued_ms"] < B * 1000
    triggers = {
        row["account"]: row
        for row in plans["decisions"]
        if row["version"] == 4 and row["action"] == "recover"
    }
    reason = {r["策略"]: r for r in table(DIR / "reasons.csv")}
    assert len(triggers) == 10 and set(triggers) == set(reason)
    evidence = {str(DIR / "proof.json"): digest(DIR / "proof.json"), str(DESIGN): KEY}
    trades = []
    choices = []
    estimates = []
    branches = []
    actual = PRIOR / f"{stop}/verified.json"
    evidence[str(actual)] = digest(actual)
    proof = read(actual)
    assert proof["through"] == stop and all(
        digest(actual.parent / file) == v for file, v in proof["tables"].items()
    )
    sampled = table(actual.parent / "events.csv")
    with TemporaryDirectory() as area:
        work = Path(area)
        arms = initialize(work / "source")
        for t in range(BEGIN, B, HOUR):
            process(arms, t, evidence)
        holding = {}
        for name in triggers:
            same = arms[name, 2].state
            known = arms[name, 4]
            equal = all(
                same["positions"][s]["qty"] == item["qty"] for s, item in known.state["positions"].items()
            )
            assert equal == bool(int(reason[name]["恢复前仓位一致"]))
            for mode in range(2):
                item = deepcopy(known)
                item.folder = work / name / str(mode)
                holding[name, mode] = item
        for t in range(B, max(B + HOUR, stop), HOUR):
            process(arms, t, evidence)
            path = SOURCE / f"events/{t}"
            tape, signal, paid = (read(path / f) for f in ("market.json", "decision.json", "funding.json"))
            for (name, mode), branch in holding.items():
                assert not signal["targets"][name]["due"]
                if t == B and mode == 1:
                    apply(branch, triggers[name], signal, tape, paid)
                    assert branch.state["trades"] == arms[name, 4].state["trades"]
                else:
                    advance(branch.state, branch.folder, name, signal, tape, paid, False)
        quote = read(SOURCE / f"events/{B}/market.json")
        first = quote["before"]
        finish = read(SOURCE / f"events/{stop}/before.json")
        evidence[str(SOURCE / f"events/{stop}/before.json")] = digest(SOURCE / f"events/{stop}/before.json")
        for name in triggers:
            ref = triggers[name]
            current = arms[name, 4]
            prior = holding[name, 0]
            once = holding[name, 1]
            restores = [r for r in once.state["trades"] if B * 1000 <= r["ts"] < (B + HOUR) * 1000]
            nominal = math.fsum(abs(r["quantity"] * r["price"]) for r in restores)
            fee = math.fsum(r["fee"] for r in restores)
            final = dict(ref["before"])
            for row in restores:
                s = row["symbol"]
                final[s] += row["quantity"]
                trades.append(
                    [
                        name,
                        s,
                        row["ts"],
                        ref["before"][s],
                        ref["recovery"][s],
                        row["quantity"],
                        row["price"],
                        row["fee"],
                        row["book_sha256"],
                    ]
                )
            desired = math.fsum(
                abs((ref["before"][s] - v) * midpoint(first[s])) for s, v in ref["recovery"].items()
            )
            residual = math.fsum(abs((final[s] - v) * midpoint(first[s])) for s, v in ref["recovery"].items())
            entries = []
            for mode, instance in enumerate([prior, once, current]):
                state = instance.state
                count = fees = draw = movement = spread = rate = reserve = net = 0.0
                if stop > B:
                    terminal = SOURCE / f"events/{stop}/market.json"
                    evidence[str(terminal)] = digest(terminal)
                    advance(state, instance.folder, name, None, read(terminal), None, True)
                    pieces, report = account(instance.folder, state, B, stop, first, finish)
                    assert not state["invalid"] and not report.missing
                    net = report.net
                    movement = report.price_pnl + report.spread
                    spread, fees, rate, reserve = report.spread, report.fee, report.funding, report.reserve
                    count = report.count
                    assert abs(net - movement + spread + fees + rate + reserve) < 1.0e-6
                    anchor = state["capital"] + math.fsum(
                        math.fsum(r["pnl"].values()) for r in state["hours"] if r["end"] <= B
                    )
                    peak = nav = anchor
                    scoped = [r for r in state["hours"] if B <= r["start"] < stop]
                    assert len(scoped) == (stop - B) // HOUR
                    for row in scoped:
                        nav += math.fsum(row["pnl"].values())
                        peak = max(peak, nav)
                        draw = max(draw, 100 * (1.0 - nav / peak))
                    assert abs(nav - anchor - net) < 1.0e-6
                    if mode == 2:
                        observed = [
                            r
                            for r in sampled
                            if r["策略"] == name and r["版本"] == "4" and r["起点北京时间"] >= bjt(B)
                        ]
                        assert (
                            len(observed) == len(scoped)
                            and abs(sum(float(r["净收益"]) for r in observed) - net) < 1.0e-6
                        )
                entries.append([net, draw, count, movement, spread, fees, rate, reserve])
                estimates.append([name, mode, METHODS[mode], (stop - B) // HOUR, *entries[-1]])
            no, yes, tracked = entries
            difference = yes[0] - no[0]
            components = [yes[3] - no[3], *[no[i] - yes[i] for i in range(4, 8)]]
            assert abs(difference - sum(components)) < 1.0e-6
            if stop == B + HOUR:
                assert abs(tracked[0] - yes[0]) < 1.0e-6
            choices.append(
                [
                    name,
                    reason[name]["解除来源"],
                    int(reason[name]["恢复前仓位一致"]),
                    desired,
                    nominal,
                    len(restores),
                    fee,
                    residual,
                ]
            )
            if stop > B:
                branches.append(
                    [
                        name,
                        (stop - B) // HOUR,
                        no[0],
                        yes[0],
                        tracked[0],
                        difference,
                        difference * HOUR / (stop - B),
                        tracked[0] - yes[0],
                        yes[1] - no[1],
                        *components,
                    ]
                )
    dest = DIR / str(stop)
    dest.mkdir(parents=True, exist_ok=True)
    results = dict(
        [
            write_table(dest, key, names, data)
            for key, names, data in [
                (
                    "orders",
                    "策略 合约 时刻毫秒 之前数量 参照恢复目标 本次成交 成交价 手续费 盘口摘要",
                    trades,
                ),
                (
                    "sizing",
                    "策略 警告消失原因 对照前持仓一致 参考调整金额 成交金额 成交数 手续费 调整后剩余金额差",
                    choices,
                ),
                (
                    "ledgers",
                    "策略 编号 名称 经过小时 净收益 最大回撤 成交数 中间价损益 成交价差与滑点 手续费 资金费 估值准备变化",
                    estimates,
                ),
                (
                    "effect",
                    "策略 经过小时 保持减仓后收益 单次恢复收益 持续评估收益 恢复相对持有增量 每小时净变化 后续干预增量 回撤差 价格影响 执行影响 手续费影响 资金费影响 估值准备影响",
                    branches,
                ),
            ]
        ]
    )
    if stop > B:
        for name in ("orders.csv", "sizing.csv"):
            assert results[name] == digest(DIR / str(B) / name)
    frozen(
        dest / "verification.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            known=evidence,
            files=results,
            through=stop,
            filled=sum(bool(r[5]) for r in choices),
            better=sum(r[5] > 1.0e-7 for r in branches),
        ),
    )
    print(len(choices), len(trades), len(estimates), sum(r[5] > 1e-7 for r in branches))
    print([r for r in choices + branches if r[0] == SPEC["lead"]])


if __name__ == "__main__":
    roll(int(sys.argv[1]))
