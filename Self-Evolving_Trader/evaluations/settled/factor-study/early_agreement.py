from __future__ import annotations
import os, sys, csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np, pandas as pd
from minute_table import OUT, DATA, read, frozen, utc, timestamp, digest, write_csv, POOLS, load_universe
from individual_store import INDIVIDUAL
from cross_tapes import AGG
from microstructure.individual import inspect_day
from inspect_individual import AUDIT
from conflicting_archives import to_hourly, equal


def warmup(s, day):
    first = timestamp(day)
    frames = []
    for y in (2023, 2024):
        bars = read(POOLS[y] / "bars.json")
        if s in bars and bars[s]["start"] <= first and bars[s]["end"] >= first + 86400 - 3600:
            frames.append((y, load_universe(POOLS[y], [s], first, first + 86400).panel))
    assert frames
    frame = frames[0][1]
    ref = np.column_stack(
        [v[:, 0] for v in (frame.open, frame.high, frame.low, frame.close, frame.volume, frame.buy)]
    )
    file = INDIVIDUAL / f"{s}-trades-{day}.zip"
    audit = inspect_day(file, int(first), float(frame.open[0, 0]), 180000)
    if not audit.counts[0]:
        raise ValueError(f"无开盘成交 {s} {day}")
    actual = to_hourly(audit.minutes, 0)
    rows = []
    for y, p in frames:
        expected = np.column_stack([x[:, 0] for x in (p.open, p.high, p.low, p.close, p.volume, p.buy)])
        gaps = np.flatnonzero(~equal(actual, expected))
        rows.extend([s, utc(first + int(h) * 3600), y, *expected[h], *actual[h]] for h in gaps)
    A = audit.minutes
    matrix = np.column_stack([A.bars, A.quantity, A.value])
    target = AUDIT / f"{day}-{s}.npy"
    if not target.exists():
        with target.with_suffix(".part").open("wb") as f:
            np.save(f, matrix, allow_pickle=False)
        target.with_suffix(".part").replace(target)
    else:
        assert np.array_equal(np.load(target, allow_pickle=False), matrix)
    receipt = AUDIT / f"{day}-{s}.json"
    frozen(
        receipt,
        dict(
            source=digest(file),
            rows=digest(target),
            irregularities=list(audit.inconsistent),
            sequence=list(audit.missing),
            counts=audit.counts.tolist(),
        ),
    )
    return rows, len(audit.missing), len(audit.inconsistent)


def confirm(task):
    s, day, original, aggregate, extra = task
    plain = INDIVIDUAL / f"{s}-trades-{day}.zip"
    bundle = AGG / f"{s}-aggTrades-{day}.zip"
    assert digest(plain) == original and digest(bundle) == aggregate
    when = timestamp(day)
    warm, seqgap, unusual = warmup(s, day) if extra else ([], 0, 0)
    filepath = AUDIT / f"{day}-{s}.npy"
    ident = digest(filepath)
    raw = pd.read_csv(plain, usecols=["id", "qty", "price", "time", "is_buyer_maker"])
    seq = raw.id.to_numpy()
    price = raw.price.to_numpy(dtype=float)
    qty = raw.qty.to_numpy(dtype=float)
    side = raw.is_buyer_maker.to_numpy()
    times = raw.time.to_numpy()
    assert side.dtype == bool and np.min(np.diff(seq)) > 0
    partial = 0
    bad = 0
    prefix = 0
    suffix = 0
    n = 0
    previous = -1
    cursor = None
    interval = 0
    starts = 0
    used = 0
    orphans = 0
    maxspan = 0
    flags = []
    with pd.read_csv(bundle, chunksize=180000) as records:
        for ag in records:
            assert ag.is_buyer_maker.dtype == bool and ag.transact_time.is_monotonic_increasing
            left = ag.first_trade_id.to_numpy()
            right = ag.last_trade_id.to_numpy()
            assert np.all(right >= left) and np.all(left[1:] > right[:-1]) and left[0] > previous
            previous = int(right[-1])
            n += len(left)
            a = seq.searchsorted(left)
            b = seq.searchsorted(right, side="right")
            if cursor is None:
                cursor = a[0]
                prefix = int(cursor)
            before = np.r_[cursor, b[:-1]]
            assert (a >= before).all() and (b >= a).all()
            orphans += int((a - before).sum())
            for j in np.flatnonzero(a > before):
                u, v = before[j], a[j]
                flags.append(
                    [
                        s,
                        day,
                        int(seq[u]),
                        int(seq[v - 1]),
                        int(times[u]),
                        3,
                        0,
                        0,
                        0,
                        0,
                        float(qty[u:v].sum()),
                        0.0,
                    ]
                )
            cursor = int(b[-1])
            outside = (left < seq[0]) | (right > seq[-1])
            partial += int(outside.sum())
            unit = ag.price.to_numpy(dtype=float)
            requested = ag.quantity.to_numpy(dtype=float)
            maker = ag.is_buyer_maker.to_numpy()
            ms = ag.transact_time.to_numpy()
            assert np.all(np.isfinite(unit) & np.isfinite(requested) & (requested > 0) & (unit > 0))
            leftidx = np.minimum(a, len(seq) - 1)
            rightidx = np.maximum(b - 1, 0)
            nz = b > a
            idx = np.column_stack((a, b)).ravel() - a[0]

            def combine(op, series):
                local = np.r_[series[a[0] : b[-1]], series[0]]
                return op.reduceat(local, idx)[::2]

            totals = np.where(nz, combine(np.add, qty), 0.0)
            numeric = np.isclose(totals, requested, rtol=1e-10, atol=1e-7)
            px = (combine(np.minimum, price) == unit) & (combine(np.maximum, price) == unit) & nz
            direct = (combine(np.logical_or, side) == maker) & (combine(np.logical_and, side) == maker) & nz
            endpoint = (left == seq[leftidx]) & (right == seq[rightidx]) & nz
            stamp = (times[leftidx] == ms) & nz
            good = (numeric & px & direct & endpoint & stamp) & ~outside
            cut = ((times[rightidx] // 60000) != (times[leftidx] // 60000)) & nz
            interval += int(cut.sum())
            maxspan = max(maxspan, int((times[rightidx] - times[leftidx]).max()))
            starts += int((good & cut).sum())
            used += int((b[good] - a[good]).sum())
            bad += int((~good & ~outside).sum())
            for j in np.flatnonzero(~good):
                flags.append(
                    [
                        s,
                        day,
                        int(left[j]),
                        int(right[j]),
                        int(ms[j]),
                        int(outside[j]),
                        int(px[j]),
                        int(direct[j]),
                        int(endpoint[j]),
                        int(stamp[j]),
                        totals[j],
                        requested[j],
                    ]
                )
    assert cursor is not None
    suffix = int(len(seq) - cursor)
    if prefix or suffix:
        for count, idx in [(prefix, 0), (suffix, -1)]:
            if count:
                flags.append(
                    [
                        s,
                        day,
                        int(seq[idx]),
                        int(seq[idx]),
                        int(times[idx]),
                        2,
                        0,
                        0,
                        0,
                        0,
                        float(qty[:prefix].sum() if idx == 0 else qty[-suffix:].sum()),
                        0.0,
                    ]
                )
    return (
        [
            s,
            day,
            int(extra),
            len(seq),
            n,
            bad,
            partial,
            prefix,
            suffix,
            used,
            interval,
            starts,
            maxspan,
            ident,
            seqgap,
            unusual,
            orphans,
        ],
        flags,
        warm,
    )


def main(mode):
    assert mode == "2023"
    receipt = OUT / "raw-2023-receipts.json"
    assert digest(receipt) == "a0a0433fd6627ee4b90544184edbf11b66c64e54ee762e7cee32e13a18d26f6c"
    jobs = [(s, day, raw["sha256"], agg["digest"], True) for s, day, raw, agg in read(receipt)]
    assert [[s, day] for s, day, *_ in jobs] == read(OUT / "raw-2023-plan.json")["calendar"]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        blocks = []
        for i, item in enumerate(pool.map(confirm, jobs)):
            blocks.append(item)
            if i % 10 == 0:
                print(i + 1, item[0][:10], flush=True)
    rows = [b[0] for b in blocks]
    errors, changed = [sum([b[j] for b in blocks], []) for j in (1, 2)]
    title = [
        "合约",
        "日期",
        "预热期",
        "逐笔计数",
        "聚合数",
        "不一致",
        "跨日组合",
        "前一日归属",
        "后一日归属",
        "核实逐笔",
        "跨分钟组",
        "核实跨分钟组",
        "最大跨度毫秒",
        "档案摘要",
        "预热跳号",
        "预热异常",
        "未归组逐笔",
    ]
    logs = [
        "合约",
        "日期",
        "首个编号",
        "末个编号",
        "时间",
        "跨日",
        "价位",
        "主动方",
        "首末编号吻合",
        "时间一致",
        "逐笔量",
        "聚合量",
    ]
    key = [
        "合约",
        "小时",
        "来源年",
        *(a + b for a in ["原小时", "逐笔"] for b in ["开", "高", "低", "收", "数量", "买量"]),
    ]
    evidence = {}
    for name, head, values in [
        ("matched", title, rows),
        ("conflicts", logs, errors),
        ("warmup", key, changed),
    ]:
        f = OUT / f"raw-{mode}-{name}.csv"
        write_csv(f, head, values)
        evidence[f.name] = digest(f)
    print(mode, len(rows), [sum(r[j] for r in rows) for j in range(3, 12)], len(errors), len(changed))
    frozen(
        OUT / f"raw-{mode}.json",
        dict(criteria=digest(OUT / "raw-2023-plan.json"), evidence=evidence, archives=len(rows)),
    )


if __name__ == "__main__":
    main(sys.argv[1])
