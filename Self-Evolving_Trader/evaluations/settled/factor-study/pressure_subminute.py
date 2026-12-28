from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import time
import math
import numpy as np
import pandas as pd
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from pressure_audit import HOME, tab
from pressure_tick_seconds import DEST as MARKET, OUT as BUCKETS
from pressure_protect_requests import DEST as ACTIONS

PLAN = HOME / "intraminute-104.json"
DEST = PLAN.with_suffix("")
KEY = "735bc1436b514f4e8aad3d98032581b5ce73fd04c0523c01f307ca94c73b5fc5"
RULES = read(PLAN)["design"]
SIGNATURES = {}
GAPS = set()
PROBLEMS = set()


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    tape = read(MARKET / "proof.json")
    assert tape["source"] == digest(Path(__file__).with_name("pressure_tick_seconds.py"))
    assert all(digest(MARKET / f) == v for f, v in tape["files"].items())
    SIGNATURES.update(tape["buckets"])
    orders = read(ACTIONS / "proof.json")
    assert orders["script"] == digest(Path(__file__).with_name("pressure_protect_requests.py"))
    assert all(digest(ACTIONS / f) == v for f, v in orders["files"].items())
    requests = tab(ACTIONS / "requests.csv")
    assert not requests.duplicated(["条件", "上限", "常规延迟", "等待", "合约", "尝试时点"]).any()
    requested = set((r.合约, r.尝试时点) for r in requests.itertuples())
    for r in tab(MARKET / "difference.csv").itertuples():
        PROBLEMS.add((r.合约, r.时刻))
    for frame in pd.read_csv(MARKET / "missing.csv", encoding="utf-8-sig", chunksize=100000):
        left = frame.前时刻.to_numpy() // 60000 * 60
        right = frame.后时刻.to_numpy() // 60000 * 60
        symbols = frame.合约.to_numpy()
        for col in set(symbols):
            keep = symbols == col
            marks = set(np.concatenate([left[keep], right[keep]]).tolist())
            GAPS.update((coin, hour) for coin, hour in requested if coin == col and hour in marks)
        for k in np.flatnonzero(right - left > 60):
            GAPS.update((coin, t) for coin, t in requested if coin == symbols[k] and left[k] < t < right[k])
    return requests


@lru_cache(maxsize=48)
def select(symbol, date):
    path = BUCKETS / f"{symbol}-{date}.npy"
    if path.name not in SIGNATURES:
        return None
    assert digest(path) == SIGNATURES[path.name]
    return np.load(path, mmap_mode="r", allow_pickle=False)


def execute(data, base, desired, minimum, step, scheme, delay, share):
    remaining = desired
    count = 0
    size = 0.0
    first = -1
    final = -1
    amount = 0.0
    low = 0.0
    high = 0.0
    for second in range(delay, 60):
        at = base + second
        quantity, value, number, _, _, floor, ceiling, _, _ = data[at, 1]
        if scheme == 0:
            size += quantity * share
            possible = math.floor(size / step + 1.0e-9) - (desired - remaining)
        else:
            if at < 5:
                continue
            prior = float(data[at - 5 : at, 1, 0].sum())
            order = min(remaining, math.floor(prior * 0.2 * share / step + 1.0e-9))
            if order * step < minimum - step * 1.0e-7:
                continue
            possible = min(order, math.floor(quantity * share / step + 1.0e-9))
        fill = min(remaining, possible)
        if fill <= 0:
            continue
        assert number and quantity > 0.0 and fill * step <= quantity + step * 1.0e-7
        price = value / quantity
        amount += fill * step * price
        low += fill * step * floor
        high += fill * step * ceiling
        remaining -= fill
        count += 1
        if first < 0:
            first = second
        final = second
        if remaining == 0:
            break
    assert 0 <= remaining <= desired and low - 1.0e-6 <= amount <= high + 1.0e-6
    return remaining, count, first, final, amount, low, high


def verify_request(row, lag, method):
    ts = row.尝试时点
    coin = row.合约
    side = utc(int(ts))[:10]
    book = select(coin, side)
    line = [
        row.条件,
        row.上限,
        row.常规延迟,
        row.等待,
        method,
        lag,
        coin,
        row.信号时点,
        ts,
        row.常规时间,
        row.原买回,
        row.请求,
        row.成交,
        row.步长,
        row.最低数量,
        row.分钟买价,
    ]
    if book is None:
        return None, [*line, "无成交档案"]
    if (coin, ts) in PROBLEMS:
        return None, [*line, "逐笔与分钟不一致"]
    assert ts % 60 == 0 and ts >= row.信号时点 + 60 * row.等待
    pos = int(ts - timestamp(side))
    units = book[pos : pos + 60, 1, 0].sum()
    value = book[pos : pos + 60, 1, 1].sum()
    assert abs(row.可见买量 - units) <= max(1.0e-6, 1.0e-8 * units)
    np.testing.assert_allclose(value / units, row.分钟买价, rtol=1.0e-8, atol=1.0e-7)
    payment = round(row.请求 / row.步长)
    assert payment > 0 and abs(row.请求 - payment * row.步长) < row.步长 * 1.0e-5
    assert row.请求 >= row.最低数量 - row.步长 * 1.0e-7
    left, interval, begin, last, actual, low, high = execute(
        book, pos, payment, row.最低数量, row.步长, method, lag, RULES["比例"]
    )
    if method == lag == 0:
        assert abs(row.成交 - (payment - left) * row.步长) < row.步长 * 1.0e-6
    filled = (payment - left) * row.步长
    expected = filled * row.分钟买价
    slip = 0.0002 * (1.0 + math.sqrt(row.请求 * row.开盘价 / max(1.0, row.事前成交额 * 0.001)))
    ratio = (1.0 + slip) * (1.0 + 0.00075)
    return [
        *line,
        filled,
        actual,
        expected,
        left * row.步长,
        left * row.步长 * row.分钟买价,
        interval,
        begin,
        last,
        (actual - expected) * ratio,
        (low - expected) * ratio,
        (high - expected) * ratio,
        int((coin, ts) in GAPS),
        int(bool(left)),
        int(bool(filled)),
    ], None


def main():
    started = time.time()
    requests = setup()
    traces = []
    skipped = []
    for r in requests.itertuples():
        for lag in RULES["秒延迟"]:
            for method in RULES["方案"]:
                record, missing = verify_request(r, lag, method)
                if missing:
                    skipped.append(missing)
                else:
                    traces.append(record)
    line = "条件 上限 常规延迟 等待 方法 额外秒 合约 信号 尝试 普通窗口 原买回 请求 分钟成交 步长 最低数量 原分钟价格 "
    keys = "秒成交 秒成交额 对照额 剩余 未成交额 成交秒数 首次秒 末次秒 成本差 秒内最低差 秒内最高差 有编号间断 部分或无成交 有成交"
    assert len(traces) + len(skipped) == len(requests) * 10
    fields = (line + keys).split()
    assert all(len(t) == len(fields) for t in traces)
    table = pd.DataFrame(traces, columns=fields)
    table["成交日期"] = pd.to_datetime(table.尝试, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    table["请求额"] = table.请求 * table.原分钟价格
    by = table.groupby("条件 上限 常规延迟 等待 方法 额外秒 成交日期".split(), sort=True)
    summary = by.agg(
        请求数=("请求", "size"),
        有成交=("有成交", "sum"),
        不足=("部分或无成交", "sum"),
        间断=("有编号间断", "sum"),
        原计划=("请求额", "sum"),
        可比金额=("对照额", "sum"),
        未成交额=("未成交额", "sum"),
        价格影响=("成本差", "sum"),
        最低=("秒内最低差", "sum"),
        最高=("秒内最高差", "sum"),
        最慢秒=("末次秒", "max"),
    ).reset_index()
    np.testing.assert_allclose(summary.原计划, summary.可比金额 + summary.未成交额, rtol=1.0e-10, atol=1.0e-6)
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, header, rows in [
        ("fills", fields, traces),
        ("issues", (line + "原因").split(), skipped),
        ("days", list(summary.columns), summary.to_numpy().tolist()),
    ]:
        out = DEST / (name + ".csv")
        write_csv(out, header, rows)
        files[out.name] = digest(out)
    frozen(
        DEST / "proof.json",
        dict(
            registered=KEY,
            source=digest(Path(__file__)),
            ticks=digest(MARKET / "proof.json"),
            orders=digest(ACTIONS / "proof.json"),
            files=files,
            elapsed=time.time() - started,
        ),
    )
    print(
        "已验证分秒成交",
        len(requests),
        len(traces),
        len(skipped),
        len(summary),
        len(GAPS),
        time.time() - started,
    )


if __name__ == "__main__":
    main()
