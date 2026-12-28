from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import sys
from pathlib import Path
from zipfile import ZipFile
import datetime as dt
import numpy as np
import pandas as pd
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pilot_spot_archives import SPEC, ROOT, PLAN, KEY, tasks
from pressure_audit import tab


def period(label):
    day = len(label) == 10
    at = timestamp(label if day else label + "-01")
    if day:
        return at, at + 86400
    date = dt.datetime.fromtimestamp(at, dt.timezone.utc)
    year = date.year + int(date.month == 12)
    other = date.replace(year=year, month=date.month % 12 + 1)
    return at, int(other.timestamp())


def month(row, start, array):
    asset, stamp, file, sha, _ = row
    a, b = period(stamp)
    f = ROOT / "archives" / file
    assert digest(f) == sha == read(f.with_suffix(".json"))["sha256"]
    with ZipFile(f) as bundle, bundle.open(bundle.namelist()[0]) as raw:
        data = pd.read_csv(raw, header=None)
    assert data.shape[1] == 12 and len(data) > 0
    opens = data[0].to_numpy(dtype=np.int64)
    closes = data[6].to_numpy(dtype=np.int64)
    scale = 1000000 if opens[0] >= 10**15 else 1000
    assert np.all(np.diff(opens) > 0) and opens[0] >= a * scale and opens[-1] < b * scale
    whole = (opens % (60 * scale) == 0) & (closes - opens + 1 == 60 * scale)
    prices = data[[1, 2, 3, 4, 5, 7, 9, 10]].to_numpy(dtype=float)
    op, hi, lo, cl, q, value, buy, taker = prices.T
    valid = (
        whole
        & np.isfinite(prices).all(1)
        & (lo > 0.0)
        & (hi >= op)
        & (hi >= cl)
        & (op >= lo)
        & (cl >= lo)
        & (q >= 0.0)
        & (buy >= 0.0)
        & (value >= 0.0)
        & (taker >= 0.0)
        & (buy <= q + 1.0e-8)
        & (taker <= value + 1.0e-8)
    )
    ids = (opens[valid] // scale - start) // 60
    assert np.isnan(array[ids, 0]).all()
    array[ids] = prices[valid]
    issues = [
        [asset, stamp, int(opens[j]), int(closes[j]), float(q[j]), int(not whole[j])]
        for j in np.flatnonzero(~valid)
    ]
    return [
        asset,
        stamp,
        (b - a) // 60,
        len(data),
        len(ids),
        int((~whole).sum()),
        int((valid & (q == 0.0)).sum()),
        scale,
    ], issues


def build(name, roster):
    entries = []
    issues = []
    holes = []
    start = timestamp(SPEC["起始"])
    end = timestamp(SPEC["采购截止"])
    path = ROOT / "minute" / f"{name}.npy"
    temp = path.with_suffix(".part")
    array = np.lib.format.open_memmap(temp, mode="w+", dtype="<f8", shape=((end - start) // 60, 8))
    array[:] = np.nan
    for r in roster:
        if r[0] != name:
            continue
        report, problems = month(r, start, array)
        entries.append(report)
        issues.extend(problems)
    missing = np.flatnonzero(~np.isfinite(array[:, 0]))
    for part in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
        if len(part):
            holes.append(
                [name, utc(start + int(part[0]) * 60), utc(start + (int(part[-1]) + 1) * 60), len(part)]
            )
    array.flush()
    del array
    if path.exists():
        assert digest(temp) == digest(path)
    else:
        temp.replace(path)
    return entries, issues, holes, digest(path)


def main(n):
    begin = time.time()
    base = read(ROOT / "received.json")
    assert (
        base["plan"] == KEY == digest(PLAN)
        and base["ok"] == digest(ROOT / "sources.csv")
        and base["missing"] == digest(ROOT / "absent.csv")
    )
    assert digest(Path(__file__).with_name("pilot_spot_archives.py")) == base["program"]
    registry = tab(ROOT / "sources.csv")
    absent = tab(ROOT / "absent.csv")
    assert sorted(map(tuple, registry[["交易对", "时段"]].values)) == sorted(
        set(tasks()) - set(map(tuple, absent[["交易对", "时段"]].values))
    )
    roster = list(registry.itertuples(index=False, name=None))
    (ROOT / "minute").mkdir(exist_ok=True, parents=True)
    by = {}
    names = SPEC["标的"]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        workers = {pool.submit(build, c, roster): c for c in names}
        for f in as_completed(workers):
            by[workers[f]] = f.result()
    rows, bad, gaps = ([v for c in names for v in by[c][j]] for j in range(3))
    assert len(rows) == len(roster)
    files = {}
    for k, labels, items in [
        ("counts", "交易对 时段 应有分钟 记录数 有效数 区间异常 零成交 时间单位", rows),
        ("issues", "交易对 时段 开始 结束 数量 区间异常", bad),
        ("holes", "交易对 开始 截止 缺口分钟", gaps),
    ]:
        f = ROOT / (k + ".csv")
        write_csv(f, labels.split(), items)
        files[f.name] = digest(f)
    frozen(
        ROOT / "proof.json",
        dict(
            raw=digest(ROOT / "received.json"),
            plan=KEY,
            source=digest(Path(__file__)),
            symbols={k: by[k][3] for k in names},
            files=files,
            elapsed=time.time() - begin,
        ),
    )
    print(
        "分钟验证",
        len(rows),
        sum(r[4] for r in rows),
        len(bad),
        sum(h[-1] for h in gaps),
        time.time() - begin,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
