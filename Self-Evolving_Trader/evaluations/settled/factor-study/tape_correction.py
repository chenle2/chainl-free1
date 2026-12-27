from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import pandas as pd, numpy as np
from minute_table import (
    POOLS,
    OUT,
    DATA,
    MinuteTrades,
    MinutePrices,
    read,
    frozen,
    utc,
    timestamp,
    write_csv,
    digest,
    load_universe,
)
from minute_store import key, active, paths
from reviewed_prices import validate, sources, save
from check_early_hours import FOUR, EXPECTED, PLAN
from inspect_individual import AUDIT
from conflicting_archives import equal
from sim.rate_fit import month_edges

HOME = FOUR / "reconstructed"


def selected():
    return {**sources(), 2023: HOME / "2023", 2024: HOME / "2024"}


def panel(year, gaps):
    source = sources()[year]
    target = selected()[year]
    assert source != target
    target.mkdir(exist_ok=True, parents=True)
    for name in ["pool.json", "bars.json"]:
        if not (target / name).exists():
            (target / name).write_bytes((source / name).read_bytes())
        assert digest(target / name) == digest(source / name)
    limits = read(source / "bars.json")
    symbols = {s: f"s{i}" for i, s in enumerate(sorted(limits))}
    with np.load(source / "panel.npz", allow_pickle=False) as f:
        entries = {k: v.copy() for k, v in f.items()}
    sub = gaps[gaps.来源年 == year]
    for record in sub.itertuples(index=False, name=None):
        s, stamp, y = record[:3]
        index = (timestamp(stamp) - limits[s]["start"]) // 3600
        assert index >= 0
        px = entries[symbols[s] + "_price"][:, index]
        qty = entries[symbols[s] + "_volume"][:, index]
        assert equal(np.r_[px / 1e9, qty], np.asarray(record[3:9]))
        px[:] = np.rint(np.asarray(record[9:13]) * 1.0e9).astype(np.int64)
        qty[:] = record[13:15]
    save(entries, target / "panel.npz")
    return [
        year,
        len(sub),
        digest(source / "panel.npz"),
        digest(target / "panel.npz"),
        digest(target / "pool.json"),
        digest(target / "bars.json"),
    ]


def recover(job):
    a, b, days = job
    stamp = utc(a)[:7]
    names = [task[0] for task in active(2023) if task[1] == a]
    assert len(names) == 20
    data = load_universe(selected()[2023], names, a, b)
    receipts = read(OUT / "archived-2023.json")
    changes = []
    series = {}
    n = 0
    for j, s in enumerate(names):
        task = (s, a, b)
        original = paths(task)[0]
        if not original.exists():
            original = FOUR / (key(task) + ".zip")
        assert digest(original) == receipts[key(task)]["sha256"]
        table = pd.read_csv(original)
        data_interval = table[(table.open_time >= a * 1000) & (table.open_time < b * 1000)]
        assert np.array_equal(data_interval.open_time.to_numpy(), np.arange(a, b, 60) * 1000)
        bars = data_interval[["open", "high", "low", "close"]].to_numpy(dtype=float)
        total = data_interval[["volume", "quote_volume"]].to_numpy(dtype=float)
        buy = data_interval[["taker_buy_volume", "taker_buy_quote_volume"]].to_numpy(dtype=float)
        sell = total - buy
        raw = np.column_stack([bars, sell[:, 0], buy[:, 0], sell[:, 1], buy[:, 1]])
        for (sym, d), signature in days.items():
            if sym != s or d[:7] != stamp:
                continue
            start = (timestamp(d) - a) // 60
            f = AUDIT / f"{d}-{s}.npy"
            assert digest(f) == signature
            check = read(f.with_suffix(".json"))
            assert check["rows"] == signature
            t = np.load(f, allow_pickle=False)
            before = raw[start : start + 1440]
            off = np.flatnonzero(~equal(t, before))
            for i in off:
                changes.append([s, utc(timestamp(d) + int(i) * 60), *before[i], *t[i]])
            before[:] = t
        series[s] = raw
        frame = MinuteTrades(a, raw[:, :4], raw[:, 4:6], raw[:, 6:])
        assert np.isfinite(raw).all() and (raw[:, :4] > 0).all() and (raw[:, 4:] >= 0).all()
        assert (raw[:, :4].max(1) == raw[:, 1]).all() and (raw[:, :4].min(1) == raw[:, 2]).all()
        low, high = raw[:, 2:3], raw[:, 1:2]
        assert ((frame.quantity * low - frame.value) < 1e-6).all() and (
            (frame.value - frame.quantity * high) < 1.0e-6
        ).all()
        bad, observed, expected = validate(frame, data.panel, j)
        if len(bad):
            k = bad[0]
            raise ValueError((stamp, s, len(bad), k, observed[k], expected[k]))
        n += len(observed)
    file = HOME / f"{stamp}.npz"
    save(series, file)
    print(stamp, len(changes), n, flush=True)
    return stamp, digest(file), changes, n


@lru_cache(maxsize=13)
def prices(stamp):
    assert stamp.startswith("2023-")
    evidence = read(OUT / "fixed-2023.json")
    file = HOME / f"{stamp}.npz"
    assert evidence["criteria"] == EXPECTED and digest(file) == evidence["prices"][stamp]
    raw = {}
    with np.load(file, allow_pickle=False) as f:
        for s in f.files:
            x = f[s]
            raw[s] = MinuteTrades(timestamp(stamp + "-01"), x[:, :4], x[:, 4:6], x[:, 6:])
    return MinutePrices(raw, 0.05, 15, 42)


def main():
    assert digest(PLAN) == EXPECTED
    source = OUT / "raw-2023.json"
    stamp = read(OUT / "midnight-2023.json")
    assert stamp["prior"] == digest(source) and stamp["table"] == digest(OUT / "midnight-2023.csv")
    assert all(digest(OUT / k) == v for k, v in read(source)["evidence"].items())
    reviews = pd.read_csv(OUT / "raw-2023-matched.csv")
    assert (reviews.不一致 + reviews.未归组逐笔 + reviews.后一日归属).sum() == 0
    assert (reviews.核实跨分钟组 == reviews.跨分钟组).all()
    assert int(reviews.跨日组合.sum() + reviews.前一日归属.sum()) == stamp["joints"] == 4
    hourly = pd.read_csv(OUT / "raw-2023-warmup.csv")
    assert len(hourly) == 32
    manifests = [panel(y, hourly) for y in (2023, 2024)]
    days = {(r.合约, r.日期): r.档案摘要 for r in reviews.itertuples()}
    assert len(days) == 104
    jobs = [(a, b, days) for a, b in month_edges(timestamp("2023-01-01"), timestamp("2024-01-01"))]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as ex:
        results = list(ex.map(recover, jobs))
    edits = sum([r[2] for r in results], [])
    count = sum(r[3] for r in results)
    assert count == 20 * 8760
    invalid = pd.read_csv(OUT / "invalid-2023.csv")
    assert set(zip(invalid.合约, invalid.时间)).issubset(set(tuple(v[:2]) for v in edits))
    out = OUT / "changes-2023.csv"
    write_csv(
        out,
        [
            "合约",
            "时刻",
            *(
                p + x
                for p in ("原", "逐笔")
                for x in ["开", "高", "低", "收", "卖量", "买量", "卖额", "买额"]
            ),
        ],
        edits,
    )
    frozen(
        OUT / "fixed-2023.json",
        dict(
            criteria=EXPECTED,
            prior=digest(OUT / "midnight-2023.json"),
            archive=digest(OUT / "archived-2023.json"),
            prices={m: d for m, d, _, _ in results},
            periods=manifests,
            checks=count,
            changes=len(edits),
            revision=digest(out),
        ),
    )
    print(count, len(edits), len(hourly))


if __name__ == "__main__":
    main()
