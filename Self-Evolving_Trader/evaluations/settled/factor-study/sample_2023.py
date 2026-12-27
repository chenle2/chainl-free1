from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import os, sys, time
import httpx
from minute_store import OUT, DATA, RULE, SIGNATURE, active, paths, key, get_one
from sim.group_ledger import read, frozen
from sim.regime_observation import digest


def acquire(year, workers, cutoff):
    assert 1 <= workers <= 2 and year == 2023 and digest(OUT / "method.json") == SIGNATURE
    assert (
        digest(OUT / "check-2023.json") == "f2f6de9869be4a887bab4de23923060cadbc068cb07d87b00348feeb42c9264b"
    )
    directory = DATA / str(year)
    directory.mkdir(parents=True, exist_ok=True)
    jobs = list(active(year))
    assert len(jobs) == len({key(j) for j in jobs})
    frozen(OUT / f"calendar-{year}.json", [list(job) for job in jobs])
    print("目标", year, len(jobs), flush=True)
    counts = {}
    total = 0
    marks = 0
    errors = []
    with (
        httpx.Client(
            timeout=httpx.Timeout(36.0, connect=8.0),
            proxy=os.environ.get("CHAINL_MARKET_PROXY"),
            trust_env=False,
        ) as c,
        TemporaryDirectory(dir=directory) as f,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def run(job):
            return get_one(c, f, job, cutoff)

        for i, (job, q) in enumerate(zip(jobs, pool.map(run, jobs), strict=True), 1):
            state, size, points = q
            counts[state] = counts.get(state, 0) + 1
            total += size
            marks += points
            if state in {"invalid", "failed"}:
                errors.append(key(job))
            if i % 40 == 0 and state != "waiting":
                print(i, len(jobs), counts, flush=True)
    valid = len(jobs) - len(errors) - counts.get("waiting", 0)
    print(year, valid, len(jobs), total, marks, counts, flush=True)
    if valid == len(jobs):
        raw = {key(k): read(paths(k)[1]) for k in jobs}
        frozen(OUT / f"receipts-{year}.json", raw)
        print("已验证", digest(OUT / f"receipts-{year}.json"))
    else:
        print("未取得", errors[:15])


if __name__ == "__main__":
    acquire(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
