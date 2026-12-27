from __future__ import annotations
from functools import lru_cache
import numpy as np, pandas as pd
from pathlib import Path
from minute_table import (
    month_table,
    DATA,
    OUT,
    POOLS,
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
from conflicting_archives import equal
from inspect_individual import AUDIT
from sim.rate_fit import month_edges

POLICY = "b5bd65340a0ba750c85499b314628d29029029262b51a1e096fcd48e947ba158"
DIRECTORY = DATA / "repaired"


def signed():
    assert digest(OUT / "repair-policy.json") == POLICY
    assert all(digest(OUT / file) == d for file, d in read(OUT / "repair-policy.json")["sources"].items())
    s = read(OUT / "support.json")
    assert s["unsupported"] == 0
    assert all(digest(OUT / file) == d for file, d in s["table"].items())
    for k in ["raw-full", "raw-adjacent"]:
        results = read(OUT / (k + ".json"))
        if k == "raw-full":
            assert all(digest(OUT / file) == d for file, d in results["evidence"].items())
        else:
            assert digest(OUT / (k + ".csv")) == results["proof"]


def sources():
    return {**POOLS, 2024: DIRECTORY / "2024", 2025: DIRECTORY / "2025"}


def save(panel, dest):
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as npz:
            assert set(npz.files) == set(panel)
            for k, v in panel.items():
                assert np.array_equal(npz[k], v)
    else:
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **panel)
        dest.with_suffix(".part").replace(dest)


def correct_annual(year, corrections):
    source = POOLS[year]
    dest = sources()[year]
    assert source != dest
    dest.mkdir(exist_ok=True, parents=True)
    for f in ["pool.json", "bars.json"]:
        if (dest / f).exists():
            assert digest(dest / f) == digest(source / f)
        else:
            (dest / f).write_bytes((source / f).read_bytes())
    span = read(dest / "bars.json")
    symbols = {s: f"s{j}" for j, s in enumerate(sorted(span))}
    with np.load(source / "panel.npz", allow_pickle=False) as f:
        table = {k: r.copy() for k, r in f.items()}
    count = 0
    for row in corrections.itertuples(index=False, name=None):
        s, t, _, _, _ = row[:5]
        if not t.startswith(str(year)):
            continue
        index = (timestamp(t) - span[s]["start"]) // 3600
        assert index >= 0
        key = symbols[s]
        price = table[key + "_price"][:, index]
        volume = table[key + "_volume"][:, index]
        old = np.array(row[5:11])
        new = np.array(row[11:17])
        assert equal(np.r_[price / 1e9, volume], old)
        assert not equal(old, new)
        price[:] = np.rint(new[:4] * 1.0e9).astype(np.int64)
        volume[:] = new[4:]
        count += 1
    save(table, dest / "panel.npz")
    return dict(
        before=digest(source / "panel.npz"),
        after=digest(dest / "panel.npz"),
        pool=digest(dest / "pool.json"),
        bars=digest(dest / "bars.json"),
        changed=count,
    )


def index(source):
    data = {}
    for s, date, _, _, _, bad, mid, front, post, known, g, checked, offset, identity, *_ in source.itertuples(
        index=False, name=None
    ):
        assert not bad and not mid and not post and checked == g
        f = AUDIT / f"{date}-{s}.npy"
        assert digest(f) == identity
        data[s, date] = f
    return data


def validate(current, p, j):
    n = len(current.bars) // 60
    bars = current.bars.reshape(n, 60, 4)
    qty = current.quantity.reshape(n, 60, 2)
    first = np.column_stack(
        [
            bars[:, 0, 0],
            bars[:, :, 1].max(1),
            bars[:, :, 2].min(1),
            bars[:, 59, 3],
            qty.sum((1, 2)),
            qty[:, :, 1].sum(1),
        ]
    )
    target = np.column_stack([v[:n, j] for v in (p.open, p.high, p.low, p.close, p.volume, p.buy)])
    return np.flatnonzero(~equal(first, target)), first, target


def build_month(slice_, corrections, files):
    a, b = slice_
    stamp = utc(a)[:7]
    year = int(stamp[:4])
    old = month_table(stamp)
    changes = {}
    names = list(old.markets)
    prime = load_universe(sources()[year], names, a, b)
    selection = corrections[corrections.时刻.str.startswith(stamp) & (corrections.预热 == 0)]
    count = 0
    for s, rows in selection.groupby("合约"):
        data = old.markets[s]
        x = np.column_stack([data.bars, data.quantity, data.value])
        for r in rows.itertuples(index=False, name=None):
            when = timestamp(r[1])
            position = (when - data.opening) // 60
            off = (when % 86400) // 60
            raw = files[s, r[1][:10]]
            if raw not in cached:
                cached[raw] = np.load(raw, allow_pickle=False)
            expected = cached[raw][off]
            assert equal(x[position], np.array(r[7:15])) and equal(expected, np.array(r[15:23]))
            assert r[4] == 0 and not equal(x[position], expected)
            x[position] = expected
            count += 1
        changes[s] = x
    errors = []
    n = 0
    for j, s in enumerate(names):
        if s in changes:
            x = changes[s]
            series = MinuteTrades(a, x[:, :4], x[:, 4:6], x[:, 6:8])
        else:
            series = old.markets[s]
        assert series.opening == a and len(series.bars) // 60 == int(prime.live[:, j].sum())
        bad, v, p = validate(series, prime.panel, j)
        n += len(v)
        for row in bad:
            errors.append([s, utc(a + int(row) * 3600), *p[row], *v[row]])
    file = DIRECTORY / (stamp + ".npz")
    if changes:
        save(changes, file)
    return dict(count=count, symbols=sorted(changes), digest=digest(file) if changes else "", hours=n), errors


@lru_cache(maxsize=18)
def restored(stamp):
    old = month_table(stamp)
    if stamp.startswith("2026-"):
        return old
    meta = read(OUT / "repaired.json")
    assert meta["policy"] == POLICY and meta["issues"] == 0
    change = meta["months"][stamp]
    if not change["symbols"]:
        return old
    path = DIRECTORY / (stamp + ".npz")
    assert digest(path) == change["digest"]
    result = dict(old.markets)
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == change["symbols"]
        for s in change["symbols"]:
            m = data[s]
            result[s] = MinuteTrades(old.markets[s].opening, m[:, :4], m[:, 4:6], m[:, 6:8])
    return MinutePrices(result, old.participation, old.minutes, old.closing_minutes)


cached = {}


def main():
    signed()
    matched = pd.read_csv(OUT / "raw-full-matched.csv")
    hours = pd.read_csv(OUT / "support-hours.csv")
    minutes = pd.read_csv(OUT / "support-minutes.csv")
    amount = pd.read_csv(OUT / "support-amount.csv")
    remaining = pd.read_csv(OUT / "support-remaining.csv")
    assert len(minutes) == 2986 and len(hours) == 171 and (minutes.未归组笔数 == 0).all()
    assert (amount.有聚合记录 == 1).all() and (remaining.符合分钟 == 1).all()
    assert not hours.duplicated(["合约", "时刻"]).any()
    assert not minutes.duplicated(["合约", "时刻"]).any()
    files = index(matched)
    roots = {str(y): correct_annual(y, hours) for y in (2024, 2025)}
    assert sum(x["changed"] for x in roots.values()) == len(hours)
    months = {}
    errors = []
    for dates in month_edges(timestamp("2024-01-01"), timestamp("2026-12-25")):
        stamp = utc(dates[0])[:7]
        months[stamp], missing = build_month(dates, minutes, files)
        errors.extend(missing)
        print(stamp, months[stamp]["count"], len(missing), flush=True)
    count = sum(m["count"] for m in months.values())
    assert count == len(minutes[minutes.预热 == 0])
    write_csv(
        OUT / "repair-check.csv",
        ["合约", "时间", *(v + x for v in ["小时", "分钟"] for x in ["开", "高", "低", "收", "量", "买量"])],
        errors,
    )
    print("核对", len(errors), sum(m["hours"] for m in months.values()), count, len(hours))
    if not errors:
        frozen(
            OUT / "repaired.json",
            dict(
                policy=POLICY,
                roots=roots,
                months=months,
                minutes=count,
                hours=len(hours),
                issues=len(errors),
                check=digest(OUT / "repair-check.csv"),
            ),
        )


if __name__ == "__main__":
    main()
