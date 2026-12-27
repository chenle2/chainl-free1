from __future__ import annotations
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import math, sys, csv
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from matched_fills import trace_matched, Shortfall
from minute_table import OUT
from reserved_factors import verify, allocation, Windowed, GROUP, FIX, PLAN, EXPECTED
from reserved_factors import setup as reserve
from component_replay import setup as included

HOME = OUT / "change-limit"
INTENT = "18ef90d3e28fb37ed5227307a1b05aa8b0686bbb039fc0fe252ce9c77da72a1e"


def data(year, flag):
    if year < 2026:
        return reserve(year, flag)
    roots, regular, monthly, start, stop, quote, _, signals = included(year, flag)
    return roots, regular, monthly, start, stop, quote, signals


def reference(year, flag, trial):
    root = OUT / ("components" if year == 2026 else "rechecked-components") / f"{trial}-{year}-{int(flag)}"
    evidence = read(root / "verified.json")
    assert evidence["failed"] == 0 and all(digest(root / k) == v for k, v in evidence["files"].items())
    with (root / "table.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.reader(f))[1:]
    pnl = np.load(root / "days.npz", allow_pickle=False)["pnl"]
    return {
        (int(r[3]), int(r[4]), int(r[5])): (pnl[i], int(r[16]), float(r[9])) for i, r in enumerate(records)
    }


def guard_plan(m, phase, leg, version):
    base = 0 if version == 0 else (1, 5)[(version - 1) % 2]
    assert version in range(9)
    ids, weights, step = leg[base]
    p = m.view.panel
    first = m.initial + phase
    start = first - 1 - m.models[GROUP]["lag_hours"]
    events = np.arange(start, len(p.time) - 2, 6)
    ok = m.view.live[events] & m.view.live[events - 24]
    rise = (p.close[events] > p.close[events - 24]) & ok
    btc = p.symbols.index("BTCUSDT")
    breadth = np.sum(rise, axis=1) / np.maximum(1, ok.sum(1))
    primary = breadth >= 0.80
    broad = primary & (ok.sum(1) >= 16) & (p.close[events, btc] > p.close[events - 168, btc])
    short = weights[events].sum(1) < -0.05
    active = broad & short
    use = active if version in (7, 8) else np.full(len(events), version >= 3, dtype=bool)
    changed = weights.copy()
    at = events[use]
    ratio = 1.0 / 3 if version in (5, 6) else 0.5
    initial = leg[0][1][at]
    changed[at] = initial + ratio * (weights[at] - initial)
    assert (abs(changed[at]) <= np.maximum(abs(initial), abs(weights[at])) + 1.0e-10).all()
    assert (
        abs(changed[at]).sum(1) <= np.maximum(abs(initial).sum(1), abs(weights[at]).sum(1)) + 1.0e-9
    ).all()
    effect = abs(changed[events] - weights[events]).sum(1) > 1.0e-10
    trace = [
        (
            int(p.time[i]) + 7200,
            float(width),
            bool(s),
            bool(v),
            float(weights[i].sum()),
            float(changed[i].sum()),
        )
        for i, width, s, v in zip(events, breadth, use, effect, strict=True)
        if v
    ]
    assert not np.any(effect & ~use)
    return (ids, changed, step), trace, int(active.sum())


def measure(task):
    year, flag, trial = task
    roots, regular, monthly, start, stop, quote, signals = data(year, flag)
    anchors = reference(year, flag, trial)
    events = []
    hourly = []
    unit = regular["capital"]
    outputs = []
    assets = []
    daily = []
    errors = []
    for phase in range(6):
        cache = {
            m.start: {src: allocation(m, signals[m.start], phase, src, 1) for src in (0, 1, 5)}
            for m in monthly
        }
        for arm in range(9):
            schedule = {}
            triggers = 0
            updates = 0
            for m in monthly:
                current, details, count = guard_plan(m, phase, cache[m.start], arm)
                schedule[m.start] = current
                triggers += count
                updates += len(details)
                events.extend([year, int(flag), trial, phase, arm, utc(r[0]), *r[1:]] for r in details)

            def plan(view, initial):
                symbols, forecast, cadence = schedule[int(view.panel.time[initial - phase])]
                assert view.panel.symbols == symbols and cadence == 6
                return forecast, cadence

            model = regular
            if trial == "pressure":
                prior = model["scenario"]["costs"]
                spec = dict(prior, commission=prior["commission"] * 1.5, slippage=prior["slippage"] * 2)
                model = dict(model, scenario=dict(model["scenario"], costs=spec))
            delays = (0, 60, 180) if trial == "regular" else (180, 600)
            for lag in delays:
                key = [year, int(flag), trial, phase, arm, lag]
                prices = Windowed(lag, model["scenario"]["costs"], quote)
                prices.ends = {utc(m.start)[:7]: m.end for m in monthly}
                try:
                    ledger, trades, coins = trace_matched(roots, model, start, stop, plan, prices, phase)
                except Shortfall as e:
                    errors.append([*key, str(e)])
                    continue
                net = np.array([r[1] for r in ledger])
                assert len(net) == (stop - start) // 3600 and len(trades) == len(prices.records)
                by_day = net.reshape(-1, 24).sum(1)
                assert abs(math.fsum(coins.values()) - net.sum()) < 1.0e-6
                nav = unit + np.r_[0.0, net.cumsum()]
                drawdown = 1.0 - nav / np.maximum.accumulate(nav)
                assert nav.min() > 0 and prices.tally["estimated"] == 0
                if arm < 3:
                    path, order_count, draw = anchors[phase, (0, 1, 5)[arm], lag]
                    assert len(trades) == order_count and abs(drawdown.max() * 100 - draw) < 1.0e-6
                    np.testing.assert_allclose(by_day, path, rtol=0, atol=1.0e-6)
                turnover = math.fsum(abs(r[2] * r[3]) for r in trades)
                fees = math.fsum(r[4] for r in trades)
                paid = math.fsum(r[5] for r in ledger)
                gross = math.fsum(r[3] for r in ledger) / len(ledger)
                missed = math.fsum(abs(r[3] - r[4]) * r[6] for r in prices.messages)
                outputs.append(
                    [
                        *key,
                        len(net),
                        net.mean(),
                        net.sum(),
                        100 * drawdown.max(),
                        net.min(),
                        by_day.min(),
                        turnover,
                        fees,
                        paid,
                        gross,
                        len(trades),
                        prices.tally["部分"],
                        prices.tally["未成交"],
                        missed,
                        prices.tally["expired"],
                        max((r[4] for r in prices.closing), default=0),
                        triggers,
                        updates,
                    ]
                )
                assets.extend([*key, s, v] for s, v in coins.items())
                daily.append(by_day)
                hourly.append(net)
        print(year, flag, trial, phase, len(outputs), len(errors), flush=True)
    folder = HOME / f"{trial}-{year}-{int(flag)}"
    folder.mkdir(exist_ok=True)
    key = ["年", "剔除LAB", "情景", "启动", "因素", "延迟"]
    write_csv(
        folder / "table.csv",
        key
        + [
            "小时",
            "每小时",
            "净收益",
            "最大回撤",
            "最差小时",
            "最差日",
            "调仓额",
            "交易成本",
            "资金费",
            "平均持仓",
            "交易次数",
            "部分",
            "未成交",
            "未成交额",
            "到期",
            "最长平仓秒",
            "满足条件",
            "调仓变化",
        ],
        outputs,
    )
    write_csv(
        folder / "events.csv",
        key[:5] + ["时间", "上涨比例", "触发", "实际改变", "此前净仓位", "修订净仓位"],
        events,
    )
    write_csv(folder / "coins.csv", key + ["合约", "净收益"], assets)
    write_csv(folder / "failed.csv", key + ["原因"], errors)
    np.savez_compressed(folder / "days.npz", pnl=np.stack(daily), hourly=np.stack(hourly))
    frozen(
        folder / "verified.json",
        dict(
            criteria=INTENT,
            holdout=EXPECTED,
            upstream=digest(OUT / "refit-2023.json"),
            rows=len(outputs),
            failed=len(errors),
            files={
                n: digest(folder / n)
                for n in ("table.csv", "coins.csv", "failed.csv", "days.npz", "events.csv")
            },
        ),
    )
    return len(outputs), len(errors), sum(x[16] for x in outputs)


def main(trial):
    assert trial in ("regular", "pressure")
    plan = OUT / "component-plan.json"
    assert digest(plan) == FIX and all(digest(OUT / k) == v for k, v in read(plan)["sources"].items())
    assert (
        digest(OUT / "component-stress.json")
        == "547323ca8d76a55e9561be5a1c820b487b1155a6a26f904a9e90236123bebcf5"
    )
    HOME.mkdir(exist_ok=True)
    assert digest(PLAN) == EXPECTED
    verify()
    policy = OUT / "change-limit.json"
    assert digest(policy) == INTENT and all(digest(OUT / k) == v for k, v in read(policy)["sources"].items())
    cases = [(y, False, trial) for y in (2023, 2024, 2025, 2026)] + [(2026, True, trial)]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(measure, cases))
    print(trial, rows)


if __name__ == "__main__":
    main(sys.argv[1])
