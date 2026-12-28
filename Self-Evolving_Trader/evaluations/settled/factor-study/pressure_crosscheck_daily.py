from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import pandas as pd
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import timestamp, utc
from pressure_crosscheck_archives import ROOT, KEY, roster, SPEC
from pressure_tick_seconds import seconds, OUT, DEST as ACTIVE
from pressure_prepared import load_cache
from pressure_minute_prices import OUTPUT
from pressure_audit import tab

INDEX = {}


def sources(date):
    chosen = roster()
    folder = ROOT / date
    evidence = read(folder / "acquired.json")
    assert evidence["plan"] == KEY and evidence["archive"] == digest(folder / "sources.csv")
    assert evidence["program"] == digest(Path(__file__).with_name("pressure_crosscheck_archives.py"))
    signed = read(ACTIVE / "proof.json")
    archive = tab(folder / "sources.csv")
    instruments = sorted(archive.合约.unique())
    assert chosen == instruments and len(archive) == 40
    ref = OUTPUT / "2025-0.npy"
    assert digest(ref) == read(OUTPUT / "register.json")["files"][ref.name]
    market = load_cache()[2025, 0][0]
    when = timestamp(date)
    start = int(market.clock.searchsorted(when))
    assert market.clock[start] == when and sorted(market.symbols[start]) == chosen
    existing = np.load(ref, allow_pickle=False, mmap_mode="r")[start : start + 24].reshape(1440, 20, 5)
    for j, name in enumerate(market.symbols[start]):
        subset = archive[archive.合约 == name]
        assert len(subset) == 2
        paths = {r.类型: (Path(r.文件), r.摘要) for r in subset.itertuples()}
        source = OUT / f"{name}-{date}.npy"
        INDEX[name] = dict(
            paths=paths, raw=existing[:, j], link=signed["buckets"].get(source.name), date=date, start=when
        )
    return chosen


def bundled(path, start):
    data = np.zeros((1440 * 2, 2))
    order = -1
    previous = -1
    count = 0
    following = -1
    intervals = 0
    missing = 0
    fields = [
        "agg_trade_id",
        "price",
        "quantity",
        "transact_time",
        "is_buyer_maker",
        "first_trade_id",
        "last_trade_id",
    ]
    with pd.read_csv(path, usecols=fields, chunksize=180000) as chunks:
        for v in chunks:
            q = v.quantity.to_numpy(dtype=float)
            px = v.price.to_numpy(dtype=float)
            times = v.transact_time.to_numpy()
            direction = v.is_buyer_maker.to_numpy()
            seq = v.agg_trade_id.to_numpy()
            a = v.first_trade_id.to_numpy()
            b = v.last_trade_id.to_numpy()
            assert np.all(q > 0.0) and np.all(px > 0.0) and direction.dtype == bool
            assert (
                times[0] >= max(start * 1000, previous)
                and np.all(np.diff(times) >= 0)
                and times[-1] < (start + 86400) * 1000
            )
            assert seq[0] > order and np.all(np.diff(seq) > 0) and np.all(b >= a)
            intervals += int((a[1:] <= b[:-1]).sum()) + int(a[0] <= following)
            following = int(b[-1])
            if order >= 0:
                missing += int(seq[0] - order - 1)
            missing += int(seq[-1] - seq[0] - len(seq) + 1)
            previous = int(times[-1])
            order = int(seq[-1])
            count += len(q)
            bins = ((times - start * 1000) // 60000) * 2 + (~direction).astype(np.int64)
            for j, weights in enumerate((q, q * px)):
                data[:, j] += np.bincount(bins, weights=weights, minlength=len(data))
    return data.reshape(1440, 2, 2), count, missing, intervals


def compare(name):
    metadata = INDEX[name]
    base = metadata["raw"]
    date = metadata["date"]
    start = metadata["start"]
    raw, h = metadata["paths"]["trades"]
    joined, signature = metadata["paths"]["aggTrades"]
    assert digest(raw) == h and digest(joined) == signature
    if metadata["link"]:
        ticks = OUT / f"{name}-{date}.npy"
        assert digest(ticks) == metadata["link"]
        detail = np.load(ticks, mmap_mode="r", allow_pickle=False)
    else:
        ticks = ROOT / date / f"{name}.npy"
        detail, _, _, _ = seconds(raw, date)
        if not ticks.exists():
            np.save(ticks, detail, allow_pickle=False)
        np.testing.assert_array_equal(np.load(ticks, mmap_mode="r", allow_pickle=False), detail)
    raw_minute = detail[:, :, :2].reshape(1440, 60, 2, 2).sum(1)
    group_minute, n, miss, overlap = bundled(joined, start)
    original = np.stack((base[:, 1:3], base[:, 3:5]), axis=-1)
    same = []
    for left, right in ((raw_minute, original), (group_minute, original), (raw_minute, group_minute)):
        same.append(np.all(np.isclose(left, right, rtol=1.0e-8, atol=1.0e-7), axis=(1, 2)))
    suspect = ~np.all(np.stack(same), axis=0)
    diff = []
    for j in np.flatnonzero(suspect):
        diff.append(
            [
                name,
                start + int(j) * 60,
                *[int(v[j]) for v in same],
                *original[j].ravel(),
                *raw_minute[j].ravel(),
                *group_minute[j].ravel(),
            ]
        )
    totals = [
        name,
        int(detail[:, :, 2].sum()),
        n,
        miss,
        overlap,
        *[int((~q).sum()) for q in same],
        int(suspect.sum()),
    ]
    return totals, diff, str(ticks), digest(ticks), np.stack((original, raw_minute, group_minute))


def main(offset, n):
    first = time.time()
    assert 1 <= n <= 10 and 0 <= offset <= 5
    date = utc(timestamp(SPEC["日期"]) + 86400 * offset)[:10]
    folder = ROOT / date
    names = sources(date)
    tables = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(compare, name): name for name in names}
        for f in as_completed(pending):
            tables[pending[f]] = f.result()
            if len(tables) % 5 == 0:
                print(date, len(tables), time.time() - first, flush=True)
    summary = [tables[name][0] for name in names]
    checks = [r for name in names for r in tables[name][1]]
    data = np.stack([tables[name][4] for name in names])
    replay = folder / "comparisons.npy"
    np.save(replay, data, allow_pickle=False)
    proofs = {replay.name: digest(replay)}
    index = "合约 逐笔数 聚合数 聚合编号间断数 聚合区间重叠数 逐笔不一致 聚合不一致 两种明细不同 任意差异"
    detail = "合约 时间 逐笔同分钟 聚合同分钟 逐笔同聚合 " + " ".join(
        c + s for c in ("分钟", "逐笔", "聚合") for s in ("卖量", "卖额", "买量", "买额")
    )
    for tag, labels, rows in [("counts", index, summary), ("diff", detail, checks)]:
        assert all(len(q) == len(labels.split()) for q in rows)
        file = folder / (tag + ".csv")
        write_csv(file, labels.split(), rows)
        proofs[file.name] = digest(file)
    frozen(
        folder / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            raw=digest(folder / "acquired.json"),
            names=names,
            tapes={k: [tables[k][2], tables[k][3]] for k in names},
            files=proofs,
            seconds=time.time() - first,
        ),
    )
    print("整日一致性", date, len(checks), np.sum([s[5:] for s in summary], axis=0), time.time() - first)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
