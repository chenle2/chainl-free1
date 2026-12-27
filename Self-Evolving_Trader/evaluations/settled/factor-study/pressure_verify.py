from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import csv
import sys
import time
from pathlib import Path
import numpy as np
from pressure_phase import OUT, prepared, CASES, FIELDS
from pressure_inputs import load_data, BASE
from pressure_engine import run_year
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest

BATCH = {}


def verify_one(tag):
    y, o, p = tag
    data, weights = BATCH[y, o]
    folder = OUT / f"{y}-{o}-{p}"
    receipt = folder / "verified.json"
    assert read(OUT / "receipts.json")["receipts"][folder.name] == digest(receipt)
    assert all(digest(folder / k) == v for k, v in read(receipt)["files"].items())
    with (folder / "accounts.csv").open(encoding="utf-8-sig") as f:
        expected = list(csv.DictReader(f))
    with np.load(folder / "hourly.npz") as z:
        table = z["net"]
    active = np.arange(len(data.clock)) % 6 == p
    checks = []
    for index, row in enumerate(expected):
        choice = int(row["版本"])
        lag = int(row["延迟"])
        invest = int(row["复投"])
        spec = [10000, 10000, invest, 7.5, 2.0, 4.0, 0.05, 0.005]
        start = time.perf_counter()
        stats, path, symbols, _ = run_year(data, weights[choice], active, lag, spec, False)
        values = np.array([float(row[name]) for name in FIELDS.split()])
        hours = abs(table[index] - path)
        diff = abs(values - stats)
        if hours.max() > 1.0e-6 or diff.max() > 1.0e-5:
            points = np.flatnonzero(hours > 1.0e-6)
            raise ValueError(
                (
                    tag,
                    index,
                    choice,
                    lag,
                    invest,
                    points[:5],
                    hours.max(),
                    [(k, v, s) for k, v, s in zip(FIELDS.split(), values, stats) if abs(v - s) > 1.0e-5][:8],
                )
            )
        checks.append(
            [
                y,
                o,
                p,
                choice,
                lag,
                invest,
                len(path),
                len(symbols),
                hours.max(),
                diff.max(),
                time.perf_counter() - start,
            ]
        )
    return checks


def load(y, o):
    data = load_data(y, o, True)
    data.months = [(None, None, None, None, i, j) for i, j in data.spans]
    data.proposal = {"targets": data.targets, "seen": data.seen}
    BATCH[y, o] = data, prepared(data)


def main(workers):
    load(2023, 0)
    pre = verify_one((2023, 0, 0))
    print("预校验", len(pre), np.max(np.array(pre)[:, 8:10], 0), flush=True)
    if workers == 0:
        return
    start = time.perf_counter()
    for y, o in CASES[1:]:
        load(y, o)
    jobs = [(y, o, i) for y, o in CASES for i in range(6)]
    result = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(verify_one, k) for k in jobs]):
            result.extend(f.result())
    total = time.perf_counter() - start
    assert len(result) == 1080
    home = OUT.parent / "kernel" / digest(Path(__file__).with_name("pressure_engine.py"))[:12]
    home.mkdir(parents=True, exist_ok=True)
    file = home / "checks.csv"
    write_csv(
        file,
        "年份 递补 起点 配置 延迟 复投 小时 合约数量 最大逐时偏差 最大指标偏差 耗时".split(),
        sorted(result),
    )
    frozen(
        home / "verified.json",
        dict(
            rows=len(result),
            duration=total,
            workers=workers,
            hours=int(sum(r[6] for r in result)),
            baseline=digest(OUT / "receipts.json"),
            inputs=digest(BASE / "verified.json"),
            engine=digest(Path(__file__).with_name("pressure_engine.py")),
            check=digest(Path(__file__)),
            table=digest(file),
        ),
    )
    print(
        "重算对照", len(result), sum(r[6] for r in result), total, np.max(np.array(result)[:, 8:10], 0), home
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
