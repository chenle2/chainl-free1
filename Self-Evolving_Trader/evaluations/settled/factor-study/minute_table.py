from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import numpy as np
from minute_store import DATA, OUT, active, key, paths, verify, RULE, SIGNATURE, POOLS
from microstructure.directional_volume import MinuteTrades, read_minutes, check_hours
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import timestamp, utc
from sim.liquid_panel import load_universe
from sim.volume_prices import MinutePrices
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges


def combine(args):
    a, b, jobs = args
    year = int(utc(a)[:4])
    stamp = utc(a)[:7]
    target = DATA / f"panel-{stamp}.npy"
    marker = DATA / f"panel-{stamp}.json"
    grouped = defaultdict(list)
    for job in jobs:
        if a <= job[1] < b:
            grouped[job[0]].append(tuple(job))
    ids = sorted(grouped)
    listings = load_universe(POOLS[year], ids, a, b)
    reference = listings.panel
    n = (b - a) // 60
    matrix = np.zeros((len(ids), n, 8), np.float64)
    evidence = {}
    tests = []
    cutoff = {}
    missing = []
    for j, sym in enumerate(ids):
        cursor = a
        frame = matrix[j]
        for task in sorted(grouped[sym], key=lambda row: row[1]):
            assert task[1] == cursor and task[2] <= b
            report = verify(task)
            evidence[key(task)] = report["sha256"]
            series = read_minutes(paths(task)[0], task[1], task[2])
            start = (cursor - a) // 60
            frame[start : start + len(series.bars)] = np.column_stack(
                (series.bars, series.quantity, series.value)
            )
            cursor = series.stop
        actual = frame[: (cursor - a) // 60]
        book = MinuteTrades(a, actual[:, :4], actual[:, 4:6], actual[:, 6:8])
        valid = listings.live[:, j]
        assert reference.time[valid].size * 60 == len(book.bars)
        cols = (
            reference.open[valid, j],
            reference.close[valid, j],
            reference.volume[valid, j],
            reference.buy[valid, j],
        )
        difference = check_hours(book, reference.time[valid], *cols)
        crit = np.maximum(1.0e-7, abs(np.column_stack(cols)) * 1.0e-8)
        bad = (difference > crit).any(1)
        for k in np.flatnonzero(bad):
            missing.append([stamp, utc(reference.time[valid][k]), sym, *difference[k].tolist()])
        tests.append([stamp, sym, len(book.bars), len(difference), int(sum(bad)), *np.max(difference, 0)])
        cutoff[sym] = len(book.bars)
    if not target.exists():
        with target.with_suffix(".work").open("wb") as stream:
            np.save(stream, matrix, allow_pickle=False)
        target.with_suffix(".work").replace(target)
    else:
        old = np.load(target, mmap_mode="r", allow_pickle=False)
        assert np.array_equal(old, matrix)
    frozen(
        marker,
        dict(
            period=stamp,
            start=a,
            end=b,
            rows=cutoff,
            symbols=ids,
            sources=evidence,
            digest=digest(target),
            conflicts=len(missing),
        ),
    )
    print(stamp, len(tests), len(missing), flush=True)
    return tests, missing, stamp, digest(marker)


def cache(year):
    assert digest(OUT / "method.json") == SIGNATURE
    tasks = read(OUT / f"calendar-{year}.json")
    complete = read(OUT / f"receipts-{year}.json")
    assert list(map(tuple, tasks)) == list(active(year))
    assert set(complete) == set(key(job) for job in tasks)
    intervals = month_edges(
        timestamp(str(year) + "-01-01"), min(timestamp(str(year + 1) + "-01-01"), timestamp(RULE["date"]))
    )
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        final = list(pool.map(combine, [(a, b, tasks) for a, b in intervals]))
    checks = sum([item[0] for item in final], [])
    issues = sum([item[1] for item in final], [])
    write_csv(
        OUT / f"checks-{year}.csv",
        [
            "月",
            "合约",
            "分钟",
            "小时",
            "偏离小时",
            "开价最大差",
            "收价最大差",
            "成交量最大差",
            "主动买量最大差",
        ],
        checks,
    )
    write_csv(
        OUT / f"gaps-{year}.csv", ["月", "小时", "合约", "开价差", "收价差", "成交量差", "主动买量差"], issues
    )
    frozen(
        OUT / f"verified-{year}.json",
        dict(
            method=SIGNATURE,
            inputs=digest(OUT / f"receipts-{year}.json"),
            monthly={k: h for _, _, k, h in final},
            issues=len(issues),
            minutes=sum(r[2] for r in checks),
        ),
    )
    print(year, len(checks), sum(r[2] for r in checks), len(issues))


@lru_cache(maxsize=15)
def month_table(stamp):
    path = DATA / f"panel-{stamp}.npy"
    marker = DATA / f"panel-{stamp}.json"
    verify_ = read(OUT / f"verified-{stamp[:4]}.json")
    assert verify_["method"] == SIGNATURE and verify_["monthly"][stamp] == digest(marker)
    meta = read(marker)
    assert meta["period"] == stamp and meta["digest"] == digest(path)
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    result = {}
    for i, name in enumerate(meta["symbols"]):
        panel = rows[i, : meta["rows"][name]]
        result[name] = MinuteTrades(meta["start"], panel[:, :4], panel[:, 4:6], panel[:, 6:8])
    return MinutePrices(result, RULE["fraction"], RULE["duration"], RULE["monthly_exit"])


class MinuteSource:
    def get(self, stamp, symbol, quantity, lag):
        market = month_table(utc(stamp)[:7])
        price = market.get(stamp, symbol, quantity, lag)
        if price is None:
            return None
        value, when, method = price
        if stamp % 3600 == 3599:
            assert method == "close" and when == stamp
        else:
            assert stamp + lag <= when < stamp + lag + RULE["duration"] * 60
        return value, when, method


if __name__ == "__main__":
    cache(int(sys.argv[1]))
