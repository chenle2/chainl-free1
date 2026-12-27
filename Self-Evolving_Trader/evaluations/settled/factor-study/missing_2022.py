from __future__ import annotations
import sys
import os
import time
from zipfile import ZipFile
import httpx
import pandas as pd
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from microstructure.directional_volume import COLUMNS
from collect_2022 import HOME, active, key, address, artifact, PLAN, check

DAILY = HOME / "missing-minutes"


def decode(f):
    with ZipFile(f) as z:
        items = z.infolist()
        assert len(items) == 1 and items[0].filename.endswith(".csv") and items[0].file_size < 24000000
        with z.open(items[0]) as g:
            top = g.readline().decode("utf-8-sig").strip().split(",")
        no_header = top[0].isdigit() and len(top) == 12
        assert tuple(top[: len(COLUMNS)]) == COLUMNS or no_header, (f, top)
        options = dict(header=None, names=(*COLUMNS, "ignore")) if no_header else {}
        with z.open(items[0]) as g:
            full = pd.read_csv(g, usecols=COLUMNS, **options)
    assert full.open_time.is_monotonic_increasing and not full.open_time.duplicated().any(), f
    return full


def missing_jobs(t, full):
    s, a, b = t
    needed = np.arange(a, b, 60, dtype=np.int64) * 1000
    missed = np.setdiff1d(needed, full.open_time.to_numpy())
    for ms in np.unique(missed // 86400000):
        begin = int(ms) * 86400
        yield s, begin, begin + 86400


def merge(t, f):
    full = decode(f)
    dates = list(missing_jobs(t, full))
    if not dates:
        return full
    pieces = [full]
    for row in dates:
        p = DAILY / (key(row) + ".zip")
        receipt = read(p.with_suffix(".json"))
        assert receipt["url"] == address(row) and digest(p) == receipt["digest"]
        daily = decode(p)
        _, a, b = row
        assert np.array_equal(daily.open_time, np.arange(a, b, 60) * 1000)
        overlap = daily.open_time.isin(full.open_time)
        if overlap.any():
            source = full[full.open_time.isin(daily.open_time)]
            assert np.array_equal(source.values, daily[overlap].values), (row, "日期重叠冲突")
        pieces.append(daily[~overlap])
    return pd.concat(pieces, ignore_index=True).sort_values("open_time")


def run(mode, route, cutoff):
    check()
    assert mode in ("sample", "finished") and route in ("direct", "proxy")
    DAILY.mkdir(exist_ok=True)
    tasks = list(active(2022))
    if mode == "sample":
        tasks = [t for t in tasks if (HOME / "minutes" / (key(t) + ".json")).exists()]
    else:
        assert read(HOME / "minute-evidence.json")["plan"] == PLAN
    receipts = []
    skipped = []
    with httpx.Client(
        proxy=os.environ["CHAINL_MARKET_PROXY"] if route == "proxy" else None, trust_env=False, timeout=46.0
    ) as c:
        for t in tasks:
            if time.time() >= cutoff:
                break
            f = HOME / "minutes" / (key(t) + ".zip")
            assert read(f.with_suffix(".json"))["digest"] == digest(f)
            for row in missing_jobs(t, decode(f)):
                p = DAILY / (key(row) + ".zip")
                sha = artifact(c, p, address(row))
                r = [*row, sha]
                if len(sha) == 64:
                    receipts.append(r)
                else:
                    skipped.append(r)
                if (len(receipts) + len(skipped)) % 10 == 0:
                    print(len(receipts), len(skipped), key(row), flush=True)
        else:
            if mode == "finished" and not skipped:
                frozen(
                    HOME / "missing-proof.json",
                    dict(plan=PLAN, monthly=digest(HOME / "minute-evidence.json"), receipts=receipts),
                )
    print("补齐", len(tasks), len(receipts), len(skipped), skipped[:3])


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
