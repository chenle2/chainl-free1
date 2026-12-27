from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import resource
import sys
import time
import math
from parallel_measure import (
    BASE_TIME,
    OUT,
    check,
    read,
    HOME,
    KEY,
    CASES,
    SPLIT,
    TITLES,
    NAMES,
    trial,
    compare,
    write_csv,
    frozen,
    digest,
)


def compute(n, ticket):
    assert 1 <= n <= 17 and ticket.isalnum() and len(ticket) < 18
    check()
    baseline = read(HOME / "checked.json")
    assert not baseline["failed"]
    assert all(
        digest(HOME / folder / "manifest.json") == checksum
        for folder, checksum in baseline["records"].items()
    )
    jobs = []
    grouped = {}
    for y, o in CASES:
        for tier, lags in SPLIT.items():
            width = 6 // len(lags)
            assert width * len(lags) * len(TITLES) == 54
            grouped[y, o, tier] = {}
            for uid in NAMES:
                jobs.extend((y, o, tier, uid, k, k + width) for k in range(0, 6, width))
    assert len(jobs) == 50
    sequence = sorted(jobs, key=lambda v: (v[4], -v[0], v[1], v[2], v[3]))
    opening = time.time_ns() // 1000000
    begin = time.perf_counter()
    progress = []
    checks = {}
    with TemporaryDirectory(prefix="paper-speed-") as root:
        with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as executor:
            pending = {executor.submit(trial, task): task for task in sequence}
            for item in as_completed(pending):
                task, results, duration = item.result()
                assert pending.pop(item) == task
                key = task[:3]
                bucket = grouped[key]
                bucket[task] = (task, results, duration)
                since = time.perf_counter() - begin
                progress.append(
                    [*task, len(results[0]), len(results[4]), round(duration, 6), round(since, 6)]
                )
                print("完成", len(progress), len(jobs), task, round(duration, 3), round(since, 3), flush=True)
                if len(bucket) == len(NAMES) * len(SPLIT[task[2]]):
                    reviewed = compare(Path(root), list(bucket.values()), key)
                    checks[HOME.joinpath(f"{key[2]}-{key[0]}-{key[1]}").name] = reviewed
                    bucket.clear()
    elapsed = time.perf_counter() - begin
    hours = sum(math.prod(v["size"]) for v in checks.values())
    count = sum(v["size"][0] for v in checks.values())
    assert len(checks) == 10 and len(progress) == 50 and count == 2700
    directory = OUT / ticket
    directory.mkdir(exist_ok=True, parents=True)
    table = directory / "work.csv"
    write_csv(
        table, "年份 递补 费用 策略 首个启动点 末端不含 路径数 局部记录数 运行秒 累计秒".split(), progress
    )
    workers = resource.getrusage(resource.RUSAGE_CHILDREN)
    total = workers.ru_utime + workers.ru_stime
    summary = dict(
        worker=digest(Path(__file__).with_name("parallel_measure.py")),
        ticket=ticket,
        reference=KEY,
        source=digest(Path(__file__)),
        started=opening,
        workers=n,
        seconds=elapsed,
        original_seconds=BASE_TIME,
        original_workers=5,
        paths=count,
        observations=hours,
        speed=BASE_TIME / elapsed,
        worker_seconds=total,
        cpu_mean=total / elapsed,
        results=checks,
        details=digest(table),
        cases=sum(r[7] for r in progress),
    )
    frozen(directory / "verified.json", summary)
    print(count, hours, n, elapsed, BASE_TIME / elapsed, total / elapsed)


if __name__ == "__main__":
    compute(int(sys.argv[1]), sys.argv[2])
