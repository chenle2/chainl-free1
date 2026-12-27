from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import statistics
import numpy as np
from pressure_verify import load, verify_one, CASES
from pressure_audit import HOME
from sim.regime_observation import digest
from sim.group_ledger import frozen
from sim.rate_audit import write_csv

DEST = HOME / "worker-test"
BATCH = [(a, b, c) for a, b in CASES for c in range(6)]


def verify(n, rep):
    begin = time.perf_counter()
    checks = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for r in as_completed([pool.submit(verify_one, tag) for tag in BATCH]):
            checks.extend(r.result())
    elapsed = time.perf_counter() - begin
    a = np.asarray(sorted(checks))
    assert len(a) == 1080 and sum(a[:, 6]) == 9393408
    assert a[:, 8].max() < 1.0e-6 and a[:, 9].max() < 1.0e-5
    return [
        n,
        rep,
        len(a),
        int(a[:, 6].sum()),
        elapsed,
        a[:, 8].max(),
        a[:, 9].max(),
        float(sum(a[:, -1])),
    ], a[:, :10]


def measure():
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    target = DEST / boot
    target.mkdir(parents=True, exist_ok=True)
    assert not (target / "report.json").exists()
    beg = time.time()
    for y, o in CASES:
        load(y, o)
    verify_one(BATCH[0])
    initialized = time.time() - beg
    reference = None
    result = []
    for repeat, order in enumerate([(6, 15, 30), (30, 6, 15), (15, 30, 6)]):
        for n in order:
            score, matrix = verify(n, repeat)
            print(score, flush=True)
            if reference is None:
                reference = matrix
            np.testing.assert_array_equal(reference, matrix)
            result.append(score)
    med = {str(n): statistics.median(row[4] for row in result if row[0] == n) for n in (6, 15, 30)}
    timings = target / "runs.csv"
    write_csv(timings, "进程 轮次 路径 小时 耗时 逐小时偏差 指标偏差 计算时间和".split(), result)
    frozen(
        target / "report.json",
        dict(
            boot=boot,
            preparation=initialized,
            input=digest(HOME / "phase-01/receipts.json"),
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_engine.py")),
            replay=digest(Path(__file__).with_name("pressure_verify.py")),
            file=digest(timings),
            seconds=med,
        ),
    )
    print("中位秒数", med)


if __name__ == "__main__":
    measure()
