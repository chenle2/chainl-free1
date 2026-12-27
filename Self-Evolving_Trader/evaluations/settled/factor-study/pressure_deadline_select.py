from __future__ import annotations
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_audit import HOME, tab
from pressure_net_orders import WEIGHTS, STUDY as METHODS
from pressure_prepared import STORAGE, view_at, RULES
from pressure_reset_wealth import prepare, EXPECTED, reset_span
from pressure_taper_engine import simulate

KEY = "050922aa17a4438bd1c909ca881fade5a1385e8e24c1cb2b728f39fe75070e06"
PLAN = HOME / "deadline-70.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "deadline-70"
SIZED = HOME / "amount-time-68"
RECORDS = {}
FAILED = {}
FEES = read(HOME / "amount-time-68.json")["design"]["费用"]


def scenarios(frame):
    return frame[
        ((frame.年 == 2024) & (frame.月 == 8)) | ((frame.年 == 2026) & (frame.月 == 10) & (frame.递补 == 0))
    ]


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    proof = read(SIZED / "proof.json")
    assert all(digest(SIZED / k) == v for k, v in proof["tables"].items())
    for r in scenarios(tab(SIZED / "months.csv")).itertuples():
        name = (r.模型, r.规则, r.起点, r.延迟, r.年, r.月, r.参与率, r.高成本, r.本金)
        RECORDS[name] = (r.净额, r.执行支出, r.资金费, r.笔数)
    for r in scenarios(tab(SIZED / "invalid.csv")).itertuples():
        name = (r.模型, r.规则, r.起点, r.延迟, r.年, r.月, r.参与率, r.高成本, r.本金)
        FAILED[name] = r.时间, r.合约
    assert len(FAILED) == 32 and len(RECORDS) + len(FAILED) == 1536
    prepare()


def playback(ref, month, cash, fraction, cost, variant, inspect):
    model, method, phase, lag, flag, y, o = ref
    valuation = EXPECTED[ref][-1]
    full = view_at((y, o), valuation)
    src, a, b = reset_span(full, month)
    weights = WEIGHTS[y, o, model][method][a:b]
    _, stride, turn, _, _ = METHODS["选项"][method]
    params = np.array([cash, 10000.0, flag, *FEES[cost], 4.0, fraction, turn])
    selected = np.arange(a, b) % stride == phase
    policy = METHODS["预防"]
    _, mode, _, _, maximum = RULES["规则"][policy]
    risk = STORAGE[y, o][4][policy][a:b]
    depth = STORAGE[y, o][3][lag, fraction][a:b]
    accel, speed, period, conditional, _ = STUDY["参数"][variant]
    output = simulate(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        weights,
        selected,
        lag // 60,
        params,
        inspect,
        period,
        accel,
        speed,
        conditional,
        depth,
        risk,
        mode,
        maximum,
        np.zeros(3),
    )
    return src, output


def estimate(view, t, j, old, step, lag, share):
    shift = lag // 60
    n = min(15, (len(view.clock) - t) * 60 - 42 - shift)
    side = int(old < 0)
    raw = view.minute[t, j, shift : shift + n, 1 + side]
    return step * np.floor(raw * share / step + 1.0e-9).sum()


def resolve(job):
    model, method, phase, lag, y, m, share, expensive, cash = job
    ref = model, method, phase, lag, 1, y, 0
    trace = []
    summary = []
    for mode in range(len(STUDY["参数"])):
        market, result = playback(ref, m - 1, cash, share, expensive, mode, True)
        code, t, col, net, _, _, stats, log = result
        symbol = "1000SHIBUSDT" if y == 2024 else "SUIUSDT"
        j = list(market.symbols[0]).index(symbol)
        step = market.lot[m - 1, 0, j]
        residual = log[-1, j, 1]
        available = market.exit[m - 1, j, :, int(residual < 0.0), 0]
        capacity = step * np.floor(available * share / step + 1.0e-9).sum()
        unmet = max(0.0, abs(residual) - capacity)
        if mode == 0:
            if job in RECORDS:
                assert code == 0
                np.testing.assert_allclose(
                    [net.sum(), stats[1], stats[2], stats[3]], RECORDS[job], atol=1.0e-5, rtol=0.0
                )
            else:
                assert code == 1 and (int(market.clock[t]), market.symbols[t, col]) == FAILED[job]
                assert col == j and unmet > 0.0
        tail = len(net) - 168
        protected = np.flatnonzero(log[tail:, j, 8] > 0)
        start = int(market.clock[tail + protected[0]]) if len(protected) else 0
        line = [*job, mode]
        if job in FAILED:
            for i in range(tail, len(net)):
                actual = estimate(market, i, j, log[i, j, 9], step, lag, share)
                trace.append(
                    [
                        *line,
                        int(market.clock[i]),
                        len(net) - i,
                        log[i, j, 9],
                        log[i, j, 7],
                        log[i, j, 0],
                        log[i, j, 1],
                        int(log[i, j, 8]),
                        log[i, j, 10],
                        actual,
                        market.hour[i, j, 0],
                        log[i, j, 11],
                    ]
                )
        summary.append(
            [
                *line,
                code,
                market.symbols[t, col] if code else "",
                symbol,
                start,
                residual,
                capacity,
                unmet,
                unmet * market.hour[-1, j, 1],
                net.sum() if not code else None,
                int(stats[3]) if not code else None,
            ]
        )
    return summary, trace


def series(item):
    model, method, phase, lag, flag, variant = item
    reset = 10000.0
    start2026 = None
    rows = []
    for y, o in [(2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]:
        if y == 2023:
            reset = 10000.0
        if y == 2026 and not o:
            start2026 = reset
        if o:
            reset = start2026
        ident = (model, method, phase, lag, flag, y, o)
        name = [*item, y, o]
        if reset is None:
            rows.append([*name, 4, None, None, None, None, None, None, None, None, None])
            continue
        src, out = playback(ident, -1, reset, 0.01, 0, variant, False)
        code, t, j, net, _, _, stats, _ = out
        if variant == 0:
            initial, final, trades, paid, carry, _ = EXPECTED[ident]
            assert code == 0
            np.testing.assert_allclose(
                [reset, reset + net.sum(), stats[3], stats[1], stats[2]],
                [initial, final, trades, paid, carry],
                atol=1.0e-5,
                rtol=0.0,
            )
        if code:
            rows.append(
                [*name, code, reset, None, None, None, None, None, None, int(src.clock[t]), src.symbols[t, j]]
            )
            reset = None
            continue
        nav = reset + np.r_[0.0, net.cumsum()]
        risk = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
        change = 100.0 * np.min(np.diff(nav) / nav[:-1])
        rows.append([*name, 0, reset, nav[-1], net.mean(), risk, change, stats[1], stats[2], 0, ""])
        reset = reset + net.sum()
    return rows


def main(n):
    started = time.time()
    setup()
    grid = sorted([*RECORDS, *FAILED])
    first = resolve(next(iter(FAILED)))
    print("旧失败", len(first[0]), time.time() - started, flush=True)
    spans = sorted(set(key[:5] for key in EXPECTED))
    years = [(*item, k) for item in spans for k in range(len(STUDY["参数"]))]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        cases = list(pool.map(resolve, grid, chunksize=10))
        reports = list(pool.map(series, years, chunksize=3))
    rows = [row for values in cases for row in values[0]]
    trace = [row for values in cases for row in values[1]]
    paths = [row for values in reports for row in values]
    DEST.mkdir(exist_ok=True, parents=True)
    names = "模型 方案 相位 延迟 年 月 参与率 高成本 初始 方法 "
    files = {}
    for label, title, values in [
        (
            "cases",
            names + "状态 失败合约 观察合约 首次限制 最后数量 末段可成交量 差额 未平仓金额 净收益 成交数",
            rows,
        ),
        (
            "trace",
            names
            + "时刻 剩余小时 之前数量 原始目标 最终目标 成交后数量 提前限制 可用量预测 实际容量 开盘价 权益",
            trace,
        ),
        (
            "annual",
            "模型 方案 相位 延迟 复投 方法 年 递补 状态 期初 期末 每小时 回撤 时跌幅 执行支出 资金费 失败时间 失败合约",
            paths,
        ),
    ]:
        assert all(len(r) == len(title.split()) for r in values), label
        output = DEST / (label + ".csv")
        write_csv(output, title.split(), values)
        files[output.name] = digest(output)
    frozen(
        DEST / "proof.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            engine=digest(Path(__file__).with_name("pressure_taper_engine.py")),
            files=files,
            seconds=time.time() - started,
        ),
    )
    print("核对", len(rows), len(trace), len(paths), sum(r[10] != 0 for r in rows), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
