from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile
import time
import sys
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import timestamp
from microstructure.individual import FIELDS
from pressure_tick_archives import universe, DEST, KEY, first_record
from pressure_prepared import load_cache
from pressure_minute_prices import OUTPUT
from pressure_shock_observation import DEST as PRICE
from pressure_audit import tab

OUT = DEST / "seconds"
MARKETS = {}
DETAIL = {}


def validate():
    keys = universe()
    seal = read(DEST / "acquired.json")
    assert seal["signed"] == KEY and seal["sources"] == digest(DEST / "sources.csv")
    assert seal["manifest"] == digest(DEST / "requested.json")
    assert seal["program"] == digest(Path(__file__).with_name("pressure_tick_archives.py"))
    records = tab(DEST / "sources.csv")
    assert sorted((r.合约, r.日期) for r in records.itertuples()) == sorted(keys)
    mapping = load_cache()
    for year in range(2022, 2027):
        src = mapping[year, 0][0]
        MARKETS[year] = src
        tape = OUTPUT / f"{year}-0.npy" if year != 2022 else PRICE / "eligible-hours.npy"
        assert digest(tape) == read(PRICE / "proof.json")["trades"][f"{year}-0.npy"]
        DETAIL[year] = np.load(tape, mmap_mode="r", allow_pickle=False)
    return [(r.合约, r.日期, Path(r.文件), r.摘要) for r in records.itertuples()]


def seconds(path, day):
    start = timestamp(day) * 1000
    fields, example = first_record(path)
    assert (not fields or tuple(fields) == FIELDS) and len(example) == 6
    layout = {} if fields else dict(header=None, names=FIELDS)
    mass = np.zeros((172800, 9))
    first = np.full(172800, np.iinfo(np.int64).max, dtype=np.int64)
    last = np.full(172800, -1, dtype=np.int64)
    mass[:, 5] = np.inf
    previous = -1
    prior_time = -1
    earliest = -1
    missing = []
    conflicts = 0
    rows = 0
    with (
        ZipFile(path) as archive,
        archive.open(archive.namelist()[0]) as stream,
        pd.read_csv(stream, chunksize=160000, **layout) as chunks,
    ):
        for block in chunks:
            assert not block.isna().any().any()
            if block.empty:
                continue
            price = block.price.to_numpy(dtype=float)
            qty = block.qty.to_numpy(dtype=float)
            notional = block.quote_qty.to_numpy(dtype=float)
            buyer = block.is_buyer_maker.to_numpy()
            instant = block.time.to_numpy(dtype=np.int64)
            seq = block.id.to_numpy(dtype=np.int64)
            assert buyer.dtype == bool and seq[0] > previous and np.all(np.diff(seq) > 0)
            assert (
                instant[0] >= max(start, prior_time)
                and instant[-1] < start + 86400000
                and np.all(np.diff(instant) >= 0)
            )
            assert (qty > 0.0).all() and (price > 0.0).all() and (notional > 0.0).all()
            if previous >= 0 and seq[0] > previous + 1:
                missing.append([previous, int(seq[0]), prior_time, int(instant[0])])
            for r in np.flatnonzero(np.diff(seq) > 1):
                missing.append([int(seq[r]), int(seq[r + 1]), int(instant[r]), int(instant[r + 1])])
            if earliest < 0:
                earliest = int(seq[0])
            previous = int(seq[-1])
            prior_time = int(instant[-1])
            conflicts += int(np.count_nonzero(~np.isclose(notional, qty * price, rtol=1.0e-10, atol=1.1e-8)))
            rows += len(seq)
            side = (~buyer).astype(np.int64)
            bucket = ((instant - start) // 1000) * 2 + side
            for j, weights in enumerate((qty, qty * price, None)):
                mass[:, j] += np.bincount(bucket, weights=weights, minlength=172800)
            np.minimum.at(mass[:, 5], bucket, price)
            np.maximum.at(mass[:, 6], bucket, price)
            for signal in (0, 1):
                indices = np.flatnonzero(side == signal)
                if len(indices) == 0:
                    continue
                sorted_ids = bucket[indices]
                first_pos = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
                last_pos = np.r_[first_pos[1:] - 1, len(indices) - 1]
                before = indices[first_pos]
                end = indices[last_pos]
                b = bucket[before]
                new = first[b] == np.iinfo(np.int64).max
                first[b[new]] = instant[before[new]]
                last[b] = instant[end]
                mass[b[new], 3] = price[before[new]]
                mass[b, 4] = price[end]
    assert rows == mass[:, 2].sum() and (previous - earliest + 1) == rows + sum(
        x[1] - x[0] - 1 for x in missing
    )
    busy = mass[:, 2] > 0
    assert np.array_equal(busy, last >= 0) and np.all(last[busy] >= first[busy])
    mass[busy, 7] = first[busy] - start
    mass[busy, 8] = last[busy] - start
    mass[~busy, 5] = 0.0
    assert np.isfinite(mass).all() and np.all(mass >= 0.0)
    average = mass[busy, 1] / mass[busy, 0]
    assert np.all(average >= (1 - 1.0e-9) * mass[busy, 5]) and np.all(average <= (1 + 1.0e-9) * mass[busy, 6])
    return mass.reshape(86400, 2, 9), rows, missing, conflicts


def aggregate(job):
    symbol, when, file, h = job
    assert digest(file) == h
    start = timestamp(when)
    year = int(when[:4])
    src = MARKETS[year]
    first = int(src.clock.searchsorted(start))
    assert int(src.clock[first]) == start
    j = list(src.symbols[first]).index(symbol)
    target = OUT / f"{symbol}-{when}.npy"
    bins, count, missing, conflicts = seconds(file, when)
    current = bins.reshape(1440, 60, 2, 9).sum(1)
    series = np.column_stack((current[:, :, 0], current[:, :, 1]))
    base = DETAIL[year][first : first + 24, :, j, 1:].reshape(-1, 4)
    valid = np.repeat(src.hour[first : first + 24, j, 5] > 0.0, 60)
    assert len(valid) == 1440
    check = np.isclose(series, base, rtol=1.0e-8, atol=1.0e-7)
    unsafe = (~check.all(1)) & valid
    diffs = [[symbol, when, start + int(i) * 60, *series[i], *base[i]] for i in np.flatnonzero(unsafe)]
    if not target.exists():
        pending = target.with_suffix(".part")
        with pending.open("wb") as handle:
            np.save(handle, bins, allow_pickle=False)
        pending.replace(target)
    np.testing.assert_array_equal(np.load(target, mmap_mode="r", allow_pickle=False), bins)
    summary = [
        symbol,
        when,
        count,
        len(missing),
        sum(x[1] - x[0] - 1 for x in missing),
        conflicts,
        int(valid.sum()),
        int(unsafe.sum()),
        int((~valid).sum()),
        float(np.abs(series[valid] - base[valid]).max()),
        int((bins[:, :, 2] > 0).sum()),
    ]
    return summary, diffs, [[symbol, when, *row] for row in missing], target.name, digest(target)


def main(n):
    started = time.time()
    jobs = validate()
    assert 1 <= n <= 12
    OUT.mkdir(exist_ok=True, parents=True)
    result = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(aggregate, k): k for k in jobs}
        for f in as_completed(pending):
            result[pending[f]] = f.result()
            if len(result) % 5 == 0:
                print("逐笔核验", len(result), time.time() - started, flush=True)
    totals = [result[k][0] for k in jobs]
    changes, missing = ([v for k in jobs for v in result[k][i]] for i in (1, 2))
    files = {}
    for label, cols, rows in [
        (
            "inventory",
            "合约 日期 明细数 间隙 漏号 成交额差异 对照分钟 数量或金额不同 未交易分钟 最大绝对差 方向秒",
            totals,
        ),
        ("difference", "合约 日期 时刻 卖量 买量 卖额 买额 原卖量 原买量 原卖额 原买额", changes),
        ("missing", "合约 日期 前编号 后编号 前时刻 后时刻", missing),
    ]:
        p = DEST / (label + ".csv")
        write_csv(p, cols.split(), rows)
        files[p.name] = digest(p)
    frozen(
        DEST / "proof.json",
        dict(
            registered=KEY,
            source=digest(Path(__file__)),
            raw=digest(DEST / "acquired.json"),
            buckets={result[k][3]: result[k][4] for k in jobs},
            files=files,
            elapsed=time.time() - started,
        ),
    )
    print(
        "核对结束", len(totals), sum(r[2] for r in totals), len(changes), len(missing), time.time() - started
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
