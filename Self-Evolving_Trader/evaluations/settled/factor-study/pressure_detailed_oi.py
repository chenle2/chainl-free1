from __future__ import annotations
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from contextlib import closing
import sys
import time
import zlib
from hashlib import sha256
import numpy as np
from sim.basket import readonly, utc
from sim.position_signals import summarize, load
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES
from pressure_inputs import load_data
from route_features import ARCHIVE, OUT, DB
from cash_replay_2022 import market, verify
from plan_2022 import DB as LEGACY
from normalized_2022 import START, END
from sim.rate_fit import month_edges

PLAN = HOME / "positions-54.json"
KEY = "9fd12d3c077c58e3ecb965c8f1d55ea6b82d15bfbfa4d7cf0bc8ce61e9cf7e72"
TARGET = HOME / "positions-54"
NAMES = read(PLAN)["design"]["字段"]
BOOK = {}
COHORT = [(2022, 0), *CASES]


def basis():
    assert digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    verify()
    for i, (a, b) in enumerate(month_edges(START, END)):
        v, raw, _ = market(a, b)
        p = v.panel
        observed = load(LEGACY, p).entries
        BOOK[2022, 0, i] = p.time, p.symbols, p.volume, v.live, observed, raw["clock"]
    for year, other in CASES:
        src = load_data(year, other, True)
        for i, (a, b) in enumerate(src.spans):
            axis = src.clock[a:b]
            stamps = np.arange(axis[0] - 960 * 3600, axis[-1] + 3600, 3600)
            terms = src.series[i, : len(stamps)]
            BOOK[year, other, i] = (
                stamps,
                src.symbols[a],
                terms[:, :, 4],
                terms[:, :, 8] > 0,
                terms[:, :, 9:],
                axis,
            )


def files(year):
    if year == 2022:
        return [LEGACY]
    name = (
        DB
        if year == 2026
        else OUT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    return [ARCHIVE, name]


def recover(key, stamps, symbols, reference):
    start = int(stamps[0])
    m = len(stamps)
    assert start % 86400 == 0 and m % 24 == 0 and len(symbols) == 20
    readings = np.full((m, len(symbols), 12, 6), np.nan, dtype=np.float32)
    source = np.full_like(reference, np.nan)
    receipt = []
    for path in files(key[0]):
        with closing(readonly(path)) as db:
            for j, name in enumerate(symbols):
                rows = db.execute(
                    "select day,samples,digest from readings where symbol=? and day>=? and day<=? and digest!='' order by day",
                    (str(name), start, int(stamps[-1])),
                )
                for day, payload, h in rows:
                    a = (day - start) // 3600
                    assert a % 24 == 0 and a + 24 <= m
                    block = np.frombuffer(zlib.decompress(payload), dtype="<f4").reshape(288, 6)
                    average, _ = summarize(block)
                    prior = source[a : a + 24, j]
                    overlap = np.isfinite(average) & np.isfinite(prior)
                    np.testing.assert_array_equal(prior[overlap], average[overlap])
                    chosen = np.isfinite(average)
                    raw = readings[a : a + 24, j]
                    raw[:] = np.where(chosen[:, None, :], block.reshape(24, 12, 6), raw)
                    prior[chosen] = average[chosen]
                    receipt.append(
                        [
                            *key,
                            str(path),
                            str(name),
                            int(day),
                            h,
                            sha256(payload).hexdigest(),
                            int(chosen.sum()),
                        ]
                    )
    np.testing.assert_array_equal(source, reference)
    result = np.where((readings > 0.0) & np.isfinite(readings), readings, np.nan).astype(np.float64)
    return np.log(result), receipt


def average(series, required):
    active = np.isfinite(series)
    count = active.sum(-1)
    amount = np.nansum(series, axis=-1)
    return np.divide(amount, count, out=np.full_like(amount, np.nan), where=count >= required)


def stats(raw, v, active):
    a = 958
    current = raw[a:]
    start = np.stack([average(current[:, :, :3, i], 2) for i in range(6)], axis=-1)
    before = np.stack([average(current[:, :, 6:9, i], 2) for i in range(6)], axis=-1)
    last = np.stack([average(current[:, :, 9:, i], 2) for i in range(6)], axis=-1)
    shift = last - before
    current_gap = last[:, :, 3] - last[:, :, 2]
    previous_gap = before[:, :, 3] - before[:, :, 2]
    oi = current[:, :, :, 0]
    d = np.diff(oi, axis=-1)
    trade = current[:, :, 1:, 5]
    buying = np.where(np.isfinite(d) & (d > 0.0), trade, np.nan)
    selling = np.where(np.isfinite(d) & (d < 0.0), trade, np.nan)
    balance = average(d, 6)
    trend = average(np.where(np.isfinite(d), d > 0.0, np.nan), 6)
    churn = np.sqrt(average((d - balance[:, :, None]) ** 2, 6))
    peak = np.max(np.where(np.isfinite(oi), oi, -np.inf), axis=-1)
    recent = np.max(np.where(np.isfinite(d), d, -np.inf), axis=-1)
    block = np.cumsum(v, axis=0)
    ix = np.arange(a, len(v))

    def turnover(end):
        quantity = block[end] - block[end - 24]
        mean = average(raw[end, :, :, 0], 8)
        return mean - np.log(np.where(quantity > 0, quantity, np.nan))

    crowd = turnover(ix)
    old = turnover(ix - 24)
    cross = average(np.sign(d) * trade, 6)
    features = np.stack(
        [
            crowd,
            shift[:, :, 0],
            shift[:, :, 3],
            current_gap - previous_gap,
            shift[:, :, 4],
            last[:, :, 5],
            last[:, :, 5] - start[:, :, 5],
            churn,
            trend,
            average(buying, 2),
            average(selling, 2),
            cross,
            crowd - old,
            current_gap,
            last[:, :, 0] - peak,
            recent,
        ],
        axis=-1,
    )
    valid = active[a:] & (np.isfinite(oi).sum(2) >= 8)
    assert features.shape[-1] == len(NAMES)
    return np.where(valid[:, :, None] & np.isfinite(features), features, np.nan)


def process(key):
    stamps, names, volume, live, expected, clock = BOOK[key]
    raw, receipt = recover(key, stamps, names, expected)
    np.testing.assert_array_equal(stamps[958:-2] + 7200, clock)
    result = stats(raw[:-2], volume[:-2], live[:-2])
    for k in [1, 147, 439]:
        length = k + 958
        earlier = stats(raw[:length], volume[:length], live[:length])
        np.testing.assert_allclose(result[:k], earlier, rtol=0.0, atol=1.0e-13, equal_nan=True)
    availability = np.isfinite(result).sum(1)
    eligible = live[958:-2].sum(1)
    report = []
    for i, name in enumerate(NAMES):
        observation = availability[:, i]
        report.append(
            [
                *key,
                utc(clock[0])[:7],
                i,
                name,
                len(clock),
                int(eligible.sum()),
                int(observation.sum()),
                int((observation >= 16).sum()),
                int((observation >= 10).sum()),
            ]
        )
    return result, receipt, report


def main(n):
    started = time.time()
    basis()
    assert len(BOOK) == 72
    first = next(iter(BOOK))
    collected = {first: process(first)}
    print("首月", first, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        batch = {pool.submit(process, k): k for k in sorted(BOOK) if k != first}
        for task in as_completed(batch):
            collected[batch[task]] = task.result()
            if len(collected) % 12 == 0:
                print(len(collected), time.time() - started, flush=True)
    TARGET.mkdir(exist_ok=True, parents=True)
    files = {}
    for y, o in COHORT:
        matrix = np.vstack([collected[y, o, i][0] for i in range(12)])
        labels = np.asarray([BOOK[y, o, i][1] for i in range(12)])
        times = np.concatenate([BOOK[y, o, i][-1] for i in range(12)])
        assert matrix.shape == (len(times), 20, len(NAMES)) and np.all(np.diff(times) == 3600)
        output = TARGET / f"{y}-{o}.npz"
        np.savez_compressed(output, symbols=labels, clock=times, factors=matrix)
        files[output.name] = digest(output)
    for name, index, header in [
        ("sources", 1, "年 递补 月序 路径 合约 日期 归档摘要 缓存摘要 有效字段"),
        (
            "availability",
            2,
            "年 递补 月序 月份 编号 指标 小时 有效合约时数 可见合约时数 覆盖十六合约 覆盖十合约",
        ),
    ]:
        p = TARGET / (name + ".csv")
        rows = [r for k in sorted(collected) for r in collected[k][index]]
        assert all(len(r) == len(header.split()) for r in rows)
        write_csv(p, header.split(), rows)
        files[p.name] = digest(p)
    frozen(
        TARGET / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            files=files,
            names=NAMES,
            months=len(BOOK),
            series=len(COHORT),
            seconds=time.time() - started,
        ),
    )
    print("已完成", len(BOOK), len(NAMES), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
