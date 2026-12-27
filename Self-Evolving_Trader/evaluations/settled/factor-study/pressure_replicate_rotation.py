from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.entry_filter import FlowHistory
from sim.position_overlay import PositionInputs
from sim.holding_filter import InterestHistory
from sim.portfolio_rotation import RiskSignal
from rotation_strategy import MinuteInterest, rotation, profile, guarded_amounts, delivery_policy
from pressure_detailed_oi import BOOK, basis, recover
from pressure_inputs import load_data
from pressure_spreads import tables
from pressure_earlier_history import monthly_volume, load_spot, market, month_edges, START, END
from pressure_deadline_select import setup, playback, DEST as REPORT, SIZED
from pressure_net_orders import WEIGHTS
from pressure_prepared import STORAGE, MARKETS
from pressure_audit import HOME, tab

PLAN = HOME / "replicate-72.json"
KEY = "cf0da46b217dca76a22738f876a8b79f7571c4700b9ebe4b57ffba271a39fcf8"
DESIGN = read(PLAN)["design"]
DEST = HOME / "replicate-72"
SOURCES = {}
TARGETS = {}
REFERENCE = {}


def calibrated():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    basis()
    load_spot()
    assert digest(REPORT / "annual.csv") == read(REPORT / "proof.json")["files"]["annual.csv"]
    annual = tab(REPORT / "annual.csv")
    for r in annual[annual.方法 == DESIGN["方法"]].itertuples():
        assert r.状态 == 0
        REFERENCE[r.模型, r.方案, r.相位, r.延迟, r.复投, r.年, r.递补] = (
            r.期初,
            r.期末,
            r.执行支出,
            r.资金费,
        )
    assert len(REFERENCE) == 192
    for i, (a, b) in enumerate(month_edges(START, END)):
        v, props, _ = market(a, b)
        panel = v.panel
        count = len(props["clock"])
        volume = monthly_volume(panel, count)
        SOURCES[2022, 0, i] = (
            props["targets"][:, 0],
            panel.close,
            v.live,
            panel.volume,
            panel.buy,
            volume[:, :, 0],
            volume[:, :, 1],
        )
    for y, o in MARKETS[1:]:
        src = load_data(y, o, True)
        spot = tables(src)[2]
        for i, (left, right) in enumerate(src.spans):
            n = right - left
            series = src.series[i, : 960 + n]
            cash = spot[i, : 168 + n]
            SOURCES[y, o, i] = (
                src.targets[left:right, 0],
                series[:, :, 3],
                series[:, :, 8] > 0.0,
                series[:, :, 4],
                series[:, :, 5],
                cash[:, :, 4],
                cash[:, :, 5],
            )


def signal(test):
    y, o, i = test
    stamps, names, volume, live, observed, clock = BOOK[test]
    source, closes, enabled, totals, purchases, spot, bought = SOURCES[test]
    raw, _ = recover(test, stamps, names, observed)
    np.testing.assert_array_equal(volume, totals)
    np.testing.assert_array_equal(enabled, live)
    samples = np.exp(raw[958:-2, :, :, 0].transpose(0, 2, 1)).reshape(-1, 20)
    ticks = np.arange(int(clock[0]) - 7200, int(clock[-1]) - 3600, 300)
    prior = observed[958:-2]
    interest = InterestHistory(stamps[934:-2], observed[934:-2, :, 0])
    position = PositionInputs(
        clock, source, stamps[:-2], closes[:-2], live[:-2], prior[:, :, 3], prior[:, :, 2], prior[:, :, 4]
    )
    trade = FlowHistory(stamps[790:-2], totals[790:-2], purchases[790:-2], spot, bought)
    history = MinuteInterest(ticks, samples)
    base = STORAGE[y, o][0]
    a, b = base.spans[i]
    schemes = []
    stats = []
    for mode in DESIGN["方案"]:
        spec = profile(mode)
        decision = rotation(position, trade, interest, history, spec, 0)
        error = np.max(np.abs(decision.targets - WEIGHTS[y, o, 56][mode][a:b]))
        if error > 1.0e-8:
            raise ValueError(("信号差异", test, mode, error))
        np.testing.assert_array_equal(decision.warnings.warning, STORAGE[y, o][4][8][a:b] > 0.0)
        if spec.interval == 2:
            np.testing.assert_array_equal(decision.active, np.arange(b - a) % 2 == 0)
        schemes.append(decision.targets)
        stats.append(
            [
                *test,
                mode,
                len(clock),
                error,
                int(decision.closing.sum()),
                int(decision.warnings.warning.sum()),
            ]
        )
    return np.stack(schemes), decision.warnings, stats


def inspect(ref, month, cash, share, cost):
    model, variant, p, delay, wealth, y, o = ref
    history, out = playback(ref, month, cash, share, cost, DESIGN["方法"], True)
    state, t, j, net, _, _, stats, records = out
    if state:
        raise ValueError(("退出失败", ref, month, cash, share, cost, t, j))
    targets, risk = TARGETS[y, o]
    setup = profile(variant)
    final = delivery_policy(delay, share)
    cap = STORAGE[y, o][3][delay, share]
    calls = 0
    early = 0
    alerts = 0
    max_error = 0.0
    for index, (a, b) in enumerate(history.spans):
        if a == b:
            continue
        shift = 0 if month == -1 else int(STORAGE[y, o][0].spans[index, 0])
        step = history.lot[index, 0]
        minimum = history.lot[index, 1]
        deadline = int(history.clock[b - 1]) + 3600
        locked = np.zeros(20, dtype=bool)
        selected = np.flatnonzero(risk[0][a + shift : b + shift].any(axis=1)) + a
        watched = np.union1d(np.arange(b - 168, b), selected)
        for row in watched:
            real = row + shift
            forecast = RiskSignal(*(v[real] for v in risk))
            prior = records[row, :, 9]
            orders = records[row, :, 7]
            balance = records[row, 0, 11]
            volume = cap[real]
            capital = 0.98 * (balance if wealth else min(balance, 10000.0))
            current = guarded_amounts(
                int(history.clock[row]),
                deadline,
                prior,
                orders,
                locked,
                step,
                minimum,
                volume,
                history.hour[row, :, 0],
                capital,
                forecast,
                final,
                setup.risk,
            )
            locked = current.delivery.restricted
            if not np.array_equal(locked, records[row, :, 8].astype(bool)):
                raise ValueError(("保护条件不一致", ref, index, row))
            error = np.max(abs(current.goal - records[row, :, 0]) / step)
            if error > 1.0e-5:
                raise ValueError(("订单数量不一致", ref, index, row, error))
            max_error = max(max_error, error)
            calls += 1
            early += int(current.accelerated.sum())
            alerts += int(current.limited.sum())
    return [
        *ref,
        month,
        cash,
        share,
        cost,
        len(net),
        net.sum() + cash,
        stats[1],
        stats[2],
        stats[3],
        calls,
        early,
        alerts,
        max_error,
    ]


def check(job):
    record, month, amount, share, cost = job
    answer = inspect(record, month, amount, share, cost)
    if month < 0:
        values = REFERENCE[record]
        err = np.max(abs(np.subtract(values[1:], answer[12:15])))
        assert err < 1.0e-5
        return [*answer, err]
    return [*answer, 0.0]


def main(workers):
    stamp = time.time()
    calibrated()
    cases = sorted(BOOK)
    values = {cases[0]: signal(cases[0])}
    print("样本", values[cases[0]][2][0], flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(signal, k): k for k in cases[1:]}
        for f in as_completed(pending):
            values[pending[f]] = f.result()
    summary = [r for k in cases for r in values[k][2]]
    for y, o in MARKETS:
        target = np.concatenate([values[y, o, i][0] for i in range(12)], axis=1)
        for i, variant in enumerate(DESIGN["方案"]):
            WEIGHTS[y, o, 56][variant] = target[i]
        risk = [
            np.vstack([getattr(values[y, o, i][1], name) for i in range(12)])
            for name in ("warning", "drop", "gap")
        ]
        TARGETS[y, o] = target, risk
    print("月份", len(summary), max(r[5] for r in summary), time.time() - stamp, flush=True)
    all_jobs = [(k, -1, v[0], 0.01, 0) for k, v in REFERENCE.items()]
    for row in tab(SIZED / "invalid.csv").itertuples():
        ref = (row.模型, row.规则, row.起点, row.延迟, 1, row.年, row.递补)
        all_jobs.append((ref, row.月 - 1, row.本金, row.参与率, row.高成本))
    assert len(all_jobs) == 224
    first = check(all_jobs[0])
    print("试算", first, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        checks = [first, *pool.map(check, all_jobs[1:])]
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, labels, rows in [
        ("months", "年 递补 月序 方案 时数 信号差 退出信号数 极端风险数", summary),
        (
            "execution",
            "模型 方案 起点 延迟 复投 年 递补 月序 期初 参与率 高成本 小时 期末 执行支出 资金费 成交数 数量检查数 加速标记 风险改变 步数误差 资金误差",
            checks,
        ),
    ]:
        path = DEST / (name + ".csv")
        assert all(len(row) == len(labels.split()) for row in rows)
        write_csv(path, labels.split(), rows)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            script=digest(Path(__file__)),
            core=digest(Path(__file__).with_name("rotation_strategy.py")),
            plan=KEY,
            files=files,
            elapsed=time.time() - stamp,
        ),
    )
    print(
        len(checks),
        sum(r[11] for r in checks),
        sum(r[16] for r in checks),
        max(r[-2] for r in checks),
        max(r[-1] for r in checks),
        time.time() - stamp,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
