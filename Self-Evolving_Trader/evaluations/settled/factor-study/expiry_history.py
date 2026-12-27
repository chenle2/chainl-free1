from __future__ import annotations
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import gc
import sys
import math
import numpy as np
from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from paired_engine import history, planned, GROUPS, config
from breadth_memory import SPLIT, broker_for, Shortfall, CASES, month_table
from expiry_signal import check, KEY, DIR, NAMES, ARMS, POINTS, observed, Filter
from winner_orders import path
from loss_engine import decompose
from review_duration import costs

PREFIX = "年 递补 情景 策略 启动 延迟"
COLUMNS = "小时 净收益 每小时 最大回撤 最差日 最差小时 成本 资金费 成交数 未成交 部分成交 总换手 平均敞口 风控调整数 可观察次数 资料缺失数 警告次数 允许次数 实际发生次 实际调整额 方向 选币 分配 成本影响 资金费影响 退出准备影响"


def simulate(calendar, model, lag, quotes, signals, mode):
    broker = broker_for(lag, model, quotes, calendar)
    funds = 10000.0
    track = []
    events = []
    adjusted = []
    fees = turn = 0.0
    deals = holds = invalid = 0
    timing = []
    for a, b, v, w, active in calendar:
        zero = np.zeros(len(v.panel.symbols))
        limits = Filter(v, active, signals[a], mode)
        rows, trades, _, held, _, _, done = path(
            v, model, a, b, w, active, broker, funds, 0, len(active), zero, zero, limits
        )
        funds = rows[-1][2]
        account = decompose(v, held, rows, w, active)
        flow = costs(v, rows, held, zero, 0.0, 0)
        np.testing.assert_allclose(account[:, 6], flow[:, 4], rtol=0, atol=1e-6)
        track.append(account)
        fees += math.fsum(order[4] for order in trades)
        turn += math.fsum(abs(order[2] * order[3]) for order in trades)
        holds += limits.holds
        invalid += limits.blind
        deals += len(trades)
        events += limits.history
        adjusted += done
        warnings = {r[0]: r for r in limits.history if r[14]}
        assert len(done) == len(warnings)
        completed = set()
        for r in done:
            if r[2] or not r[6]:
                continue
            moment = r[0]
            episode = warnings[moment][1]
            assert episode not in completed
            completed.add(episode)
            k = (moment - a) // 3600
            scheduled = np.flatnonzero(active[k + 1 :])
            n = 1 + int(scheduled[0]) if scheduled.size else len(active) - k
            timing.append((moment, n))
    frames = np.vstack(track)
    net = frames[:, 6]
    risk = 10000 + np.r_[0.0, net.cumsum()]
    assert math.isfinite(fees) and abs(funds - risk[-1]) < 1.0e-6 and deals == len(broker.records)
    draw = 100 * (1.0 - risk / np.maximum.accumulate(risk)).max()
    actual = [r for r in adjusted if not r[2] and r[6] > 0]
    summary = [
        len(net),
        net.sum(),
        net.mean(),
        draw,
        net.reshape(-1, 24).sum(1).min(),
        net.min(),
        fees,
        -frames[:, 4].sum(),
        deals,
        broker.tally["未成交"],
        broker.tally["部分"],
        turn,
        frames[:, 9].mean(),
        sum(r[2] for r in adjusted),
        holds,
        invalid,
        len(events),
        len(adjusted),
        len(actual),
        math.fsum(r[4] + r[5] for r in actual),
        *frames[:, :6].mean(0),
    ]
    assert len(POINTS.split()) == 16 and len(summary) == len(COLUMNS.split())
    return summary, frames, events, adjusted, timing


def run(job):
    year, omit, tier, pilot = job
    basis = history(year, omit, tier, tuple(NAMES))
    features = {a: observed(v, n, basis.quotes) for a, b, v, n, _, _ in basis.months}
    rows = []
    paths = []
    decisions = []
    actions = []
    missing = []
    evidence = []
    parts = []
    for name in NAMES:
        model = config(name, tier)
        idx = GROUPS.index(name)
        assert model["capital"] == 10000 and not model.get("reinvest")
        for phase in range(6):
            calendar = planned(
                basis.months, phase, basis.proposal["targets"][:, idx], basis.proposal["seen"][:, idx]
            )
            for delay in SPLIT[tier]:
                tag = [year, omit, tier, name, phase, delay]
                control, count, fees, signature = basis.reference[name, phase, delay]
                for code, title in enumerate(ARMS):
                    head = [*tag, code, title]
                    try:
                        summary, stats, moves, tickets, times = simulate(
                            calendar, model, delay, basis.quotes, features, code
                        )
                    except Shortfall as error:
                        if not code:
                            raise
                        missing.append([*head, str(error)])
                        continue
                    net = stats[:, 6]
                    if code == 0:
                        baseline = stats
                        np.testing.assert_allclose(net, control, rtol=0, atol=1.0e-6)
                        assert count == summary[8] and abs(fees - summary[6]) < 1.0e-6
                        evidence.append([*tag, abs(net - control).max(), summary[6] - fees, count, signature])
                    delta = stats - baseline
                    mark = np.zeros(len(net), dtype=int)
                    for utc, until in times:
                        i = (utc - calendar[0][0]) // 3600
                        mark[i : i + until] = 1
                        if i + until < len(mark):
                            mark[i + until] = 2
                    for period in (0, 1, 2):
                        segment = delta[mark == period]
                        parts.append([*head, period, len(segment), *segment[:, :7].sum(0)])
                    rows.append([*head, *summary])
                    decisions.extend([*tag, code, *event] for event in moves)
                    actions.extend([*tag, code, *entry] for entry in tickets)
                    paths.append(net)
                if pilot:
                    break
            if pilot:
                break
            print(year, omit, tier, name, phase, len(rows), len(decisions), len(missing), flush=True)
    if pilot:
        return year, tier, len(rows), len(decisions), len(actions), len(missing)
    dest = DIR / f"{tier}-{year}-{omit}"
    dest.mkdir(exist_ok=True, parents=True)
    refs = {}
    for title, fields, data in [
        ("profiles", PREFIX + " 版本 说明 " + COLUMNS, rows),
        ("signals", PREFIX + " 版本 " + POINTS, decisions),
        ("orders", PREFIX + " 版本 时点 请求编号 风控覆盖 计划额 减多额 减空额 笔数", actions),
        ("controls", PREFIX + " 差异 成本差 成交数 摘要", evidence),
        (
            "period",
            PREFIX + " 版本 说明 时段 小时 方向 选币 分配 成本影响 资金费影响 退出准备影响 净增量",
            parts,
        ),
        ("exits", PREFIX + " 版本 说明 原因", missing),
    ]:
        file = dest / (title + ".csv")
        header = fields.split()
        assert all(len(row) == len(header) for row in data)
        write_csv(file, header, data)
        refs[file.name] = digest(file)
    outer = dest / "pnl.npz"
    if not outer.exists():
        np.savez_compressed(outer, pnl=np.stack(paths))
    else:
        with np.load(outer, allow_pickle=False) as z:
            np.testing.assert_allclose(z["pnl"], np.stack(paths), rtol=0, atol=1.0e-7)
    refs[outer.name] = digest(outer)
    assert len(rows) + len(missing) == len(NAMES) * 6 * len(SPLIT[tier]) * len(ARMS)
    frozen(
        dest / "registry.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            logic=digest(Path(__file__).with_name("expiry_signal.py")),
            success=len(rows),
            failure=len(missing),
            files=refs,
        ),
    )
    basis.quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, len(rows), len(decisions), len(missing)


def main(n, mode):
    check()
    assert 1 <= n <= 6 and mode in ("sample", "full")
    if mode == "sample":
        for test in ((2023, 0, "regular", True), (2026, 0, "pressure", True)):
            print(run(test), flush=True)
        return
    tests = [(y, o, tier, False) for y, o in CASES for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as executor:
        outcomes = list(executor.map(run, tests))
    print(sum(s[3] for s in outcomes), sum(s[4] for s in outcomes), sum(s[-1] for s in outcomes))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
