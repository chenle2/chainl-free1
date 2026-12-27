from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.liquid_panel import load_universe
from zipfile import ZipFile, ZIP_STORED
from tempfile import TemporaryDirectory
from shutil import copyfileobj
from microstructure.individual import inspect_day, FIELDS
from record_2022 import first_record
from integrity_2022 import aggregate, valid_rows, equal
from record_2022 import EVIDENCE, HOME, PLAN, POOLS, DAY, check, calendar, day_path, FORMATS, LUNA

AUDIT = HOME / "verified"
GROUP = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)


def settings(source, fields):
    header, example = first_record(source)
    assert len(example) == len(fields)
    if header:
        assert tuple(header) == fields
        return {}
    return dict(names=fields, header=None)


def inspect_source(source, first, price):
    if not settings(source, FIELDS):
        return inspect_day(source, first, price, 180000)
    with TemporaryDirectory(dir=AUDIT) as td:
        target = Path(td) / "canonical.zip"
        with (
            ZipFile(source) as z,
            ZipFile(target, "w", compression=ZIP_STORED) as dst,
            z.open(z.namelist()[0]) as inp,
            dst.open("trades.csv", "w", force_zip64=True) as out,
        ):
            out.write((",".join(FIELDS) + "\n").encode())
            copyfileobj(inp, out, 2**20)
        return inspect_day(target, first, price, 180000)


def warmup(s, day):
    first = timestamp(day)
    frames = []
    for y in (2022, 2023):
        root = POOLS[y]
        bars = read(root / "bars.json")
        if s not in bars or first < bars[s]["start"]:
            continue
        stop = min(bars[s]["end"] + 3600, first + DAY, read(root / "pool.json")["meta"][s]["delivery"])
        if stop <= first:
            continue
        frames.append((y, stop, load_universe(root, [s], first, stop).panel))
    assert frames, (s, day)
    source = day_path(s, day, "trades")
    audit = inspect_source(source, int(first), float(frames[0][2].open[0, 0]))
    if not audit.counts[0]:
        raise ValueError(f"无开盘成交 {s} {day}")
    series = audit.minutes
    matrix = np.column_stack([series.bars, series.quantity, series.value])
    assert valid_rows(matrix).all()
    changes = []
    for y, stop, p in frames:
        observed = aggregate(matrix[: (stop - first) // 60])
        reference = np.column_stack([v[:, 0] for v in (p.open, p.high, p.low, p.close, p.volume, p.buy)])
        for h in np.flatnonzero(~equal(observed, reference)):
            changes.append([s, utc(first + int(h) * 3600), y, *reference[h], *observed[h]])
    target = AUDIT / f"{day}-{s}.npy"
    if not target.exists():
        work = target.with_suffix(".part")
        with work.open("wb") as f:
            np.save(f, matrix, allow_pickle=False)
        work.replace(target)
    else:
        assert np.array_equal(np.load(target, allow_pickle=False), matrix)
    moments = (max(k for _, k, _ in frames) - first) // 60
    record = dict(
        source=digest(source),
        rows=digest(target),
        irregularities=[list(r) for r in audit.inconsistent],
        sequence=[list(r) for r in audit.missing],
        counts=audit.counts.tolist(),
        last=audit.last_ms,
        first=audit.first_ms,
        after=int(audit.counts[moments:].sum()),
        through=first + 60 * moments,
    )
    frozen(target.with_suffix(".json"), record)
    print(
        s,
        day,
        audit.counts.sum(),
        record["after"],
        utc(audit.last_ms // 1000),
        len(audit.missing),
        len(audit.inconsistent),
        len(changes),
        flush=True,
    )
    return changes, len(audit.missing), len(audit.inconsistent)


def confirm(task):
    s, day, original, aggregate, extra = task
    plain = EVIDENCE / f"{s}-trades-{day}.zip"
    bundle = EVIDENCE / f"{s}-aggTrades-{day}.zip"
    assert digest(plain) == original and digest(bundle) == aggregate
    warm, seqgap, unusual = warmup(s, day) if extra else ([], 0, 0)
    filepath = AUDIT / f"{day}-{s}.npy"
    ident = digest(filepath)
    raw = pd.read_csv(
        plain, **settings(plain, FIELDS), usecols=["id", "qty", "price", "time", "is_buyer_maker"]
    )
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
    with pd.read_csv(bundle, **settings(bundle, GROUP), chunksize=180000) as records:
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


def run(mode, workers):
    check()
    AUDIT.mkdir(exist_ok=True)
    assert mode in ("pilot", "full") and workers in range(1, 5)
    if mode == "pilot":
        for s, d in [("1000SHIBUSDT", "2022-05-28"), LUNA]:
            keys = [digest(day_path(s, d, kind)) for kind in FORMATS]
            summary, problems, changes = confirm((s, d, *keys, True))
            print(
                summary, "冲突", len(problems), problems[:1], "重建", len(changes), changes[-1:], flush=True
            )
        return
    proof = read(HOME / "trades-evidence.json")
    assert (
        proof["plan"] == digest(HOME / "trades-plan.json") and read(HOME / "trades-plan.json")["plan"] == PLAN
    )
    jobs = [(s, day, raw["sha"], agg["sha"], True) for s, day, raw, agg in proof["records"]]
    assert [r[:2] for r in jobs] == calendar()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        blocks = list(pool.map(confirm, jobs))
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
        f = HOME / f"{name}.csv"
        write_csv(f, head, values)
        evidence[f.name] = digest(f)
    print(mode, len(rows), [sum(r[j] for r in rows) for j in range(3, 12)], len(errors), len(changed))
    frozen(
        HOME / "examined.json",
        dict(
            criteria=digest(HOME / "trades-evidence.json"),
            code=digest(Path(__file__)),
            evidence=evidence,
            archives=len(rows),
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
