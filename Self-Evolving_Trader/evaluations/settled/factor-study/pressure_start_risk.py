from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import sys
from pathlib import Path
import numpy as np
from pressure_deadline_select import FEES, STUDY as EXITS, METHODS, simulate
from pressure_prepared import STORAGE, view_at, RULES
from pressure_reset_wealth import MARK, reset_span
from pressure_net_orders import WEIGHTS
from pressure_mark_validation import margin_path, PRICES, load, LEVELS, EVENT, DEST as PRIOR
from pressure_audit import HOME, tab
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc

DEST = HOME / "start-risk-84"
SPEC = DEST.with_suffix(".json")
KEY = "e04c114f0660ef0927901473ff250f6a8280cf6af16a3d16482d54968d2a41f6"
PLAN = read(SPEC)["design"]


def calendar(group, year, month):
    if group == "早期":
        return [(2022, 0, m) for m in range(12)]
    if group in ("原名单", "末年替换"):
        return [(y, int(group == "末年替换" and y == 2026), m) for y in range(2023, 2027) for m in range(12)]
    assert group == "滚动" and 2023 <= year <= 2025 and 1 <= month <= 12
    return [(year + i // 12, 0, i % 12) for i in range(month - 1, month + 11)]


def simulate_month(key, month, start, ceiling, delay):
    y, o = key
    full = view_at(key, 0.0068 if y == 2022 else 0.0)
    src, a, b = reset_span(full, month)
    method = 52
    action = METHODS["预防"]
    assert action == 8
    weight = WEIGHTS[y, o, 56][method][a:b]
    _, stride, threshold, _, _ = METHODS["选项"][method]
    assert stride == 1 and threshold == 0.01
    selected = np.ones(b - a, dtype=np.bool_)
    setting = np.array([start, ceiling, 0, *FEES[0], 4.0, 0.01, threshold])
    assert FEES[0] == [7.5, 2]
    _, kind, _, _, maximum = RULES["规则"][action]
    risk = STORAGE[key][4][action][a:b]
    depth = STORAGE[key][3][delay, 0.01][a:b]
    accel, speed, period, condition, _ = EXITS["参数"][23]
    answer = simulate(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        weight,
        selected,
        delay // 60,
        setting,
        True,
        period,
        accel,
        speed,
        condition,
        depth,
        risk,
        kind,
        maximum,
        np.zeros(3),
    )
    status, slot, ticker, pnl, _, _, stats, ledger = answer
    if status:
        return None, [status, int(src.clock[slot]), src.symbols[slot, ticker] if ticker >= 0 else "组合"]
    np.testing.assert_allclose(ledger[:, :, 5].sum(1), pnl, atol=1.0e-6, rtol=0.0)
    first = int(src.clock[0])
    last = int(src.clock[-1]) + 3600
    assert last - first == len(pnl) * 3600
    cutoff = (EVENT - first) // 3600 if y == 2022 else -1
    full_nav, record, checks = margin_path(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        pnl,
        ledger,
        MARK[key][a:b],
        delay // 60,
        0.01,
        0,
        start,
        ceiling,
        PRICES[key][a:b],
        LEVELS,
        cutoff,
        int(EVENT % 3600 // 60),
    )
    np.testing.assert_allclose(full_nav[59::60], start + pnl.cumsum(), atol=1.0e-5, rtol=0.0)
    final = start + pnl.sum()
    np.testing.assert_allclose(record[-1, :2], final, atol=1.0e-5, rtol=0.0)
    missing = ~np.isfinite(record[:, 0])
    assert np.isnan(record[missing]).all() and np.isfinite(record[~missing]).all()
    assert np.all(record[~missing, 0] >= record[~missing, 1] - 1.0e-6)
    relative = np.divide(record[:, 2], record[:, 0], out=np.zeros(len(record)), where=record[:, 0] > 0.0)
    net = record[:, 1].copy()
    summary = [
        first,
        last,
        start,
        final,
        len(pnl),
        pnl.mean(),
        stats[0],
        stats[1],
        stats[2],
        int(stats[3]),
        int(stats[4]),
        int(stats[5]),
        stats[6],
        np.nanmin(net),
        int(missing.sum()),
        relative.max(),
        np.max(checks[2:]),
        float(np.nanmin(record[:, 3])),
    ]
    return (summary, net), None


def window(nav, origin, horizon):
    start = nav[:-horizon]
    end = nav[horizon:]
    ratio = end / start - 1.0
    idx = int(np.nanargmin(ratio))
    gaps = np.r_[0, np.cumsum(~np.isfinite(nav))]
    uninterrupted = gaps[horizon + 1 :] == gaps[: -(horizon + 1)]
    assert uninterrupted.sum() > 0
    bounded = np.min(ratio[uninterrupted])
    assert bounded >= ratio[idx] - 1.0e-10
    return [100.0 * ratio[idx], origin + idx * 60, 100.0 * bounded, int((~np.isfinite(ratio)).sum())]


def drawdown(nav, origin):
    peaks = np.fmax.accumulate(nav)
    rates = 1.0 - nav / peaks
    floor = int(np.nanargmax(rates))
    earlier = np.flatnonzero(nav[: floor + 1] == peaks[floor])
    top = int(earlier[-1])
    future = np.flatnonzero(nav[floor:] >= peaks[floor])
    recover = floor + int(future[0]) if len(future) else None
    elapsed = (recover - top) / 60.0 if recover is not None else -1.0
    return [
        100.0 * rates[floor],
        origin + top * 60,
        origin + floor * 60,
        origin + recover * 60 if recover is not None else 0,
        elapsed,
        (floor - top) / 60.0,
        nav[floor] - nav[top],
    ]


def evaluate(job):
    amount, delay, group, y, m = job
    equity = 10000.0
    summaries = []
    series = [np.array([equity])]
    for yr, o, i in calendar(group, y, m):
        batch, miss = simulate_month((yr, o), i, equity, amount, delay)
        if miss:
            return None, summaries, [*job, yr, i + 1, o, *miss]
        stats, net = batch
        if summaries:
            assert stats[0] == summaries[-1][9]
        assert stats[2] == equity and utc(stats[0])[:7] == f"{yr}-{i + 1:02d}"
        equity = stats[3]
        summaries.append([*job, yr, i + 1, o, *stats])
        series.append(net)
    origin = summaries[0][8]
    end = summaries[-1][9]
    nav = np.concatenate(series)
    assert (end - origin) // 60 == len(nav) - 1
    hours = (end - origin) // 3600
    assert abs(nav[-1] - equity) < 1.0e-5 and np.nanmin(nav) > 0.0
    risk = drawdown(nav, origin)
    loss = np.nanargmin(nav)
    measurements = [v for width in (60, 1440, 43200) for v in window(nav, origin, width)]
    report = [
        *job,
        origin,
        end,
        hours,
        equity,
        (equity - 10000.0) / hours,
        100.0 * (nav[loss] / 10000.0 - 1.0),
        origin + int(loss) * 60,
        *risk,
        *measurements,
        int(np.isnan(nav).sum()),
        max(r[23] for r in summaries),
        sum(r[14] for r in summaries),
        sum(r[15] for r in summaries),
        sum(r[16] for r in summaries),
        sum(r[17] for r in summaries),
        sum(r[18] for r in summaries),
        sum(r[19] for r in summaries),
        max(r[24] for r in summaries),
        min(r[25] for r in summaries),
    ]
    return report, summaries, None


def verify(profiles):
    path = PRIOR / "profiles.csv"
    assert digest(path) == read(PRIOR / "proof.json")["files"][path.name]
    previous = tab(path)
    valid = previous[(previous.方案 == 52) & (previous.退出 == 23) & (previous.复投 == 0)]
    verify = []
    for r in valid.itertuples():
        pair = [q for q in profiles if q[0] == 10000 and q[1] == r.延迟 and q[2] == r.样本]
        assert len(pair) == 1
        values = pair[0]
        delta = np.subtract(
            [values[8], values[9], values[12], values[19]], [r.期末, r.每小时, r.回撤, r.滚动最差小时]
        )
        np.testing.assert_allclose(delta, 0.0, atol=1.0e-6, rtol=0.0)
        verify.append([r.样本, r.延迟, *delta])
    assert len(verify) == 6
    return verify


def main(n):
    started = time.time()
    assert (
        1 <= n <= 40
        and digest(SPEC) == KEY
        and all(digest(Path(f)) == v for f, v in read(SPEC)["inputs"].items())
    )
    load()
    samples = [("原名单", 2023, 1), ("末年替换", 2023, 1), ("早期", 2022, 1)]
    samples.extend(("滚动", y, m) for y in range(2023, 2026) for m in range(1, 13))
    jobs = [
        (amount, lag, *choice)
        for amount in reversed(PLAN["金额"])
        for lag in PLAN["延迟"]
        for choice in samples
    ]
    results = {jobs[0]: evaluate(jobs[0])}
    print("核对初始金额", jobs[0], results[jobs[0]][0][:13], time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        work = {pool.submit(evaluate, job): job for job in jobs[1:]}
        for f in as_completed(work):
            results[work[f]] = f.result()
            if len(results) % 60 == 0:
                print("完成", len(results), time.time() - started, flush=True)
    profiles = [results[k][0] for k in jobs if results[k][0] is not None]
    months = [x for k in jobs for x in results[k][1]]
    failed = [results[k][2] for k in jobs if results[k][2] is not None]
    checks = verify(profiles)
    assert len(profiles) + len(failed) == len(jobs) == 546
    if not failed:
        assert len(months) == 7560
    header = "上限 延迟 样本 开始年 开始月 "
    times = " ".join(f"最差{v} 窗口{v} 连续{v} 缺少端点{v}" for v in ["小时", "日", "月"])
    schema = (
        header
        + "起始 截止 小时 期末 每小时 初始亏损 初始亏损时点 回撤 最高时点 低点 恢复时点 恢复小时 下跌小时 回撤金额 "
        + times
        + " 缺少分钟 最大敞口 成交金额 执行支出 资金费 成交数 部分成交 未成交 核对差 最低压力"
    )
    detail = (
        header
        + "年 月 递补 起始 截止 期初 期末 小时 每小时 成交金额 执行支出 资金费 成交数 部分成交 未成交 未成交额 最低估值 缺少分钟 最大敞口 核对差 最低压力"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, head, items in [
        ("profiles", schema, profiles),
        ("months", detail, months),
        ("failures", header + "年 月 递补 状态 时刻 合约", failed),
        ("checks", "样本 延迟 金额差 小时差 回撤差 滚动差", checks),
    ]:
        assert all(len(row) == len(head.split()) for row in items), name
        output = DEST / (name + ".csv")
        write_csv(output, head.split(), items)
        files[output.name] = digest(output)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            earlier=digest(PRIOR / "proof.json"),
            files=files,
            seconds=time.time() - started,
        ),
    )
    print("完整账户、月份与未完成", len(profiles), len(months), len(failed), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
