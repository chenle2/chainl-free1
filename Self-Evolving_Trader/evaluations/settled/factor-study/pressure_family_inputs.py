from __future__ import annotations
import sys
import time
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from pressure_family import inputs, specification, STORE
from pressure_audit import HOME, CASES
from pressure_engine import run_year
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

PLAN = HOME / "transfer-16.json"
KEY = "69a297863d5fa1b5cc907791ef07c7e0c96026a0e3eef880bd3f2fbdf64fe114"
DIR = HOME / "transfer-16/proposals"


def execute(job):
    y, o, family, num = job
    root = DIR / f"{y}-{o}-{family}-{num}"
    root.mkdir(parents=True, exist_ok=True)
    data, evidence, monthly, signals, series, record = STORE[y, o]
    cfg = specification(data, monthly, signals, series, family, num)
    payload = []
    for (key, name, phase, lag, invest), (net, n, fee) in evidence.items():
        if key != family or phase % 6 != num:
            continue
        weights, on, span = cfg[name, phase]
        spec = [10000.0, 10000.0, invest, 7.5, 2.0, 4.0, 0.05, 0.005]
        stats, live, _, _ = run_year(data, weights, on, lag, spec, False)
        assert abs(live - net).max() <= 1.0e-6 and n == stats[10] and abs(fee - stats[7]) < 1.0e-6
        file = root / f"{name}-{invest}-{phase}.npz"
        if lag == 180:
            np.savez_compressed(
                file,
                w=weights[on],
                rows=np.flatnonzero(on),
                curve=net,
                slow=evidence[family, name, phase, 600, invest][0],
            )
            payload.append(
                [
                    y,
                    o,
                    family,
                    name,
                    invest,
                    phase,
                    span,
                    int(on.sum()),
                    str(file.relative_to(DIR)),
                    digest(file),
                    record[family],
                ]
            )
    assert len(payload) == {"pressure": 17, "direct": 10, "slow": 8}[family]
    return payload


def build(workers):
    assert (
        1 <= workers <= 24
        and digest(PLAN) == KEY
        and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    )
    assert not (DIR / "proof.json").exists()
    begin = time.time()
    jobs = []
    for y, o in CASES:
        jobs.extend(inputs(y, o))
        print(y, o, len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(execute, j) for j in jobs]):
            rows.extend(f.result())
            print(len(rows), flush=True)
    assert len(rows) == 1050
    index = DIR / "index.csv"
    write_csv(index, "年 递补 类别 策略 复投 起点 周期 计划次数 文件 摘要 原凭据".split(), sorted(rows))
    frozen(
        DIR / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            paths=len(rows) * 2,
            index=digest(index),
            elapsed=time.time() - begin,
        ),
    )
    print("核对", len(rows) * 2, "秒", time.time() - begin)


if __name__ == "__main__":
    build(int(sys.argv[1]))
