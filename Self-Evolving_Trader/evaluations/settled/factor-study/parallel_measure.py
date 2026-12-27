from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import resource
import sys
import gc
import time
import math
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from selective_paths import (
    snapshot,
    simulate,
    config,
    history,
    planned,
    CASES,
    SPLIT,
    GROUPS,
    Shortfall,
    check,
    HOME,
    KEY,
    LABELS,
    TITLES,
    NAMES,
    EVENT_KEYS,
    PREFIX,
    month_table,
)

BASE_TIME = 1466
OUT = HOME / "performance"


def trial(task):
    y, o, tier, actor, first, last = task
    started = time.perf_counter()
    reference = history(y, o, tier, tuple(NAMES))
    features = {a: snapshot(v) for a, b, v, n, *_ in reference.months}
    result = []
    curves = []
    transactions = []
    skipped = []
    signals = []
    controls = []
    for name in [actor]:
        index = GROUPS.index(name)
        profile = config(name, tier)
        for phase in range(first, last):
            calendar = planned(
                reference.months,
                phase,
                reference.proposal["targets"][:, index],
                reference.proposal["seen"][:, index],
            )
            for lag in SPLIT[tier]:
                base = [y, o, tier, name, phase, lag]
                expected, n, paid, version = reference.reference[name, phase, lag]
                for arm, label in enumerate(TITLES):
                    try:
                        net, stats, actions, isolated = simulate(
                            profile, calendar, lag, reference.quotes, features, arm
                        )
                    except Shortfall as err:
                        if not arm:
                            raise
                        skipped.append([*base, arm, str(err)])
                        continue
                    if arm == 0:
                        np.testing.assert_allclose(net, expected, rtol=0, atol=1e-6)
                        assert n == stats[8] and abs(paid - stats[6]) < 1e-6
                        controls.append(
                            [*base, float(abs(net - expected).max()), paid - stats[6], n, version]
                        )
                    result.append([*base, arm, label, *stats])
                    curves.append(net)
                    transactions.extend([*base, arm, *r] for r in actions)
                    signals.extend([*base, *r] for r in isolated)

    reference.quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    assert len(result) + len(skipped) == 54
    return task, [result, curves, transactions, skipped, signals, controls], time.perf_counter() - started


def publish(folder, items):
    collector = [[] for _ in range(6)]
    ordered = sorted(items, key=lambda r: (NAMES.index(r[0][3]), r[0][4]))
    for task, values, elapsed in ordered:
        for bucket, entries in zip(collector, values, strict=True):
            bucket.extend(entries)
    result, curves, transactions, skipped, signals, controls = collector
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for file, cols, rows in (
        ("control", PREFIX + " 净值误差 成本差 成交数 来源", controls),
        (
            "orders",
            PREFIX + " 版本 时间 周期起点 目标合约 预计减少 强制调整 计划额 减少多头 减少空头 成交笔数",
            transactions,
        ),
        ("isolated", PREFIX + " " + EVENT_KEYS, signals),
        ("paths", PREFIX + " 版本 名称 " + LABELS, result),
        ("failed", PREFIX + " 版本 错误", skipped),
    ):
        target = folder / (file + ".csv")
        labels = cols.split()
        assert all(len(r) == len(labels) for r in rows), (file, len(labels), len(rows[0]))
        write_csv(target, labels, rows)
        files[target.name] = digest(target)
    series = folder / "series.npz"
    if series.exists():
        with np.load(series, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(curves), rtol=0, atol=1e-7)
    else:
        np.savez_compressed(series, net=np.stack(curves))
    files[series.name] = digest(series)

    return files


def compare(folder, profiles, group):
    y, o, tier = group
    expected = HOME / f"{tier}-{y}-{o}"
    registry = read(expected / "manifest.json")
    assert registry["source"] == KEY and registry["program"] == digest(
        Path(__file__).with_name("selective_paths.py")
    )
    destination = folder / expected.name
    produced = publish(destination, profiles)
    original = registry["files"]
    assert set(produced) == set(original)
    assert all(digest(expected / name) == v for name, v in original.items())
    comparisons = {k: v == original[k] for k, v in produced.items()}
    with (
        np.load(expected / "series.npz", allow_pickle=False) as old,
        np.load(destination / "series.npz", allow_pickle=False) as fresh,
    ):
        reference = old["net"]
        actual = fresh["net"]
        same = np.array_equal(reference, actual)
        error = float(abs(reference - actual).max())
        shape = list(actual.shape)
        first = sha256(reference.tobytes()).hexdigest()
        second = sha256(actual.tobytes()).hexdigest()
    result = dict(
        original=digest(expected / "manifest.json"),
        files=produced,
        equal=bool(same),
        size=shape,
        changed=[k for k, v in comparisons.items() if not v],
        error=error,
        hashes=[first, second],
    )
    print("复算", y, o, tier, shape, round(error, 12), result["changed"], flush=True)
    assert same and first == second and all(v for k, v in comparisons.items() if k != "series.npz")
    return result


def compute(n, ticket):
    assert 1 <= n <= 12 and ticket.isalnum() and len(ticket) < 18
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
