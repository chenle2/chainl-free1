from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from missing_2022 import merge
from pathlib import Path
import sys
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.liquid_panel import load_universe
from conflicting_archives import equal
from collect_2022 import HOME, check, PLAN, POOLS, active, address, key

HOUR_FIELDS = ("开", "高", "低", "收", "数量", "主动买量")
RAW_FIELDS = ("开", "高", "低", "收", "主动卖量", "主动买量", "主动卖额", "主动买额")


def source(t):
    f = HOME / "minutes" / (key(t) + ".zip")
    p = read(f.with_suffix(".json"))
    assert p["url"] == address(t) and p["digest"] == digest(f) and p["bytes"] == f.stat().st_size
    return f, p


def month_data(t):
    s, a, b = t
    f, p = source(t)
    full = merge(t, f)
    zone = full[(full.open_time >= a * 1000) & (full.open_time < b * 1000)]
    expected = np.arange(a, b, 60, dtype=np.int64) * 1000
    missing = np.setdiff1d(expected, zone.open_time.to_numpy())
    duplicates = zone.loc[zone.open_time.duplicated(), "open_time"].unique()
    assert np.array_equal(zone.open_time, expected), (s, utc(a), len(zone), missing[:10], duplicates[:10])
    assert np.array_equal(zone.close_time, expected + 59999)
    bars = zone[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    total = zone[["volume", "quote_volume"]].to_numpy(dtype=np.float64)
    buy = zone[["taker_buy_volume", "taker_buy_quote_volume"]].to_numpy(dtype=np.float64)
    sell = total - buy
    raw = np.column_stack((bars, sell[:, 0], buy[:, 0], sell[:, 1], buy[:, 1]))
    return raw, len(full) - len(zone), p["digest"]


def valid_rows(raw):
    bars = raw[:, :4]
    qty = raw[:, 4:6]
    value = raw[:, 6:]
    valid = (
        np.isfinite(raw).all(axis=1)
        & (bars.min(1) > 0)
        & (bars.min(1) == bars[:, 2])
        & (bars.max(1) == bars[:, 1])
    )
    epsilon = np.maximum(1.0e-7, value.sum(axis=1, keepdims=True) * 1.0e-12)
    valid &= (
        (qty >= 0)
        & (value >= 0)
        & (value <= qty * bars[:, 1:2] + epsilon)
        & (value >= qty * bars[:, 2:3] - epsilon)
        & ((qty == 0) | (value > 0))
    ).all(axis=1)
    return valid


def aggregate(raw):
    starts = np.arange(0, len(raw), 60)
    ends = np.minimum(starts + 59, len(raw) - 1)
    return np.column_stack(
        [
            raw[starts, 0],
            np.maximum.reduceat(raw[:, 1], starts),
            np.minimum.reduceat(raw[:, 2], starts),
            raw[ends, 3],
            np.add.reduceat(raw[:, 4:6].sum(axis=1), starts),
            np.add.reduceat(raw[:, 5], starts),
        ]
    )


def observations(t):
    s, a, b = t
    raw, extra, sha = month_data(t)
    valid = valid_rows(raw)
    ref = load_universe(POOLS[2022], [s], a, b).panel
    assert np.array_equal(ref.time, np.arange(a, b, 3600))
    hour = np.column_stack([f[:, 0] for f in (ref.open, ref.high, ref.low, ref.close, ref.volume, ref.buy)])
    minute = aggregate(raw)
    ok = equal(hour, minute) & np.logical_and.reduceat(valid, np.arange(0, len(raw), 60))
    problems = [[s, utc(a + int(i) * 60), *raw[i]] for i in np.flatnonzero(~valid)]
    changes = [
        [s, utc(a + int(i) * 3600), *hour[i], *minute[i], min(60, len(raw) - int(i) * 60)]
        for i in np.flatnonzero(~ok)
    ]
    return [s, utc(a)[:7], len(raw), len(hour), len(problems), len(changes), extra, sha], problems, changes


def run(mode, workers):
    check()
    tasks = list(active(2022))
    assert 1 <= workers <= 5 and mode in ("finished", "sample")
    if mode == "sample":
        tasks = [t for t in tasks if (HOME / "minutes" / (key(t) + ".json")).exists()]
    else:
        proof = read(HOME / "minute-evidence.json")
        assert proof["plan"] == PLAN and [tuple(r[:3]) for r in proof["rows"]] == tasks
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(observations, tasks))
    checks = [r[0] for r in result]
    problems = [v for r in result for v in r[1]]
    discrepancies = [v for r in result for v in r[2]]
    print("已复核", len(tasks), [sum(v[i] for v in checks) for i in range(2, 7)], flush=True)
    dates = sorted(set((v[1][:10], v[0]) for v in discrepancies))
    print("日期", len(dates), dates[:10], "首处", discrepancies[:1], flush=True)
    if mode == "sample":
        return
    assert all(q[-1] == v[3] for q, v in zip(checks, proof["rows"], strict=True))
    outputs = {
        "integrity.csv": (
            ["合约", "月份", "分钟", "小时", "无效分钟", "差异小时", "区间外分钟", "文件摘要"],
            checks,
        ),
        "invalid.csv": (["合约", "时间", *RAW_FIELDS], problems),
        "suspect.csv": (
            ["合约", "时间", *(kind + h for kind in ("小时", "分钟") for h in HOUR_FIELDS), "分钟数"],
            discrepancies,
        ),
    }
    for name, (header, records) in outputs.items():
        write_csv(HOME / name, header, records)
    frozen(
        HOME / "comparison.json",
        dict(
            plan=PLAN,
            source=digest(Path(__file__)),
            market=digest(POOLS[2022] / "panel.npz"),
            supplement=digest(HOME / "missing-proof.json"),
            proof=digest(HOME / "minute-evidence.json"),
            tables={n: digest(HOME / n) for n in outputs},
            review=[list(d) for d in dates],
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
