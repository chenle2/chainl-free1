from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import os, sys, time
import httpx
from sim.basket import timestamp, utc
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_fit import month_edges
from microstructure.transactions import request_archive
from microstructure.directional_volume import read_minutes
from assemble import ROOT, POOLS
from without_lab import POOL

DATA = Path("evaluations/directional")
OUT = ROOT / "iteration/minute-fills"
RULE = read(OUT / "method.json")
SIGNATURE = "c61e0281d0570bfa2ec77fb046636ce5b419db1a6f83913a99a8d811455d5cbb"


def active(year):
    root = POOLS[year]
    table = read(root / "pool.json")
    extra = read(POOL / "pool.json") if year == 2026 else table
    end = min(timestamp(str(year + 1) + "-01-01"), timestamp(RULE["date"]))
    for a, b in month_edges(timestamp(str(year) + "-01-01"), end):
        focused = set()
        for selection in (table, extra):
            row = next(v for v in selection["cohorts"] if timestamp(v["asof"]) == a)
            assert timestamp(row["source_end"]) < a
            focused.update(row["symbols"][:20])
        windows = [(a, b)]
        if utc(a).startswith("2026-12"):
            windows = [(slot, slot + 86400) for slot in range(a, b, 86400)]
        for symbol in sorted(focused):
            if not symbol.isalnum() or not symbol.endswith("USDT"):
                raise ValueError("非预期的行情合约")
            limit = table["meta"][symbol]["delivery"]
            for first, stop in windows:
                if first >= limit:
                    continue
                yield symbol, first, min(limit, stop)


def key(job):
    name, a, b = job
    t = utc(a)
    day = t.startswith("2026-12") or b - a == 86400
    period = t[:10] if day else t[:7]
    return name + "-1m-" + period


def address(job):
    filename = key(job)
    interval = "daily" if len(filename.split("-1m-")[-1]) == 10 else "monthly"
    return f"https://data.binance.vision/data/futures/um/{interval}/klines/{job[0]}/1m/{filename}.zip"


def paths(job):
    base = DATA / str(utc(job[1])[:4])
    return base / (key(job) + ".zip"), base / (key(job) + ".json")


def verify(job):
    file, proof = paths(job)
    data = read(proof)
    if not (
        data["url"] == address(job)
        and data["start"] == job[1]
        and data["end"] == job[2]
        and digest(file) == data["sha256"]
    ):
        raise ValueError("公开成交档案不一致")
    return data


def get_one(client, folder, job, cutoff):
    file, proof = paths(job)
    if proof.exists() and file.exists():
        item = verify(job)
        return "known", item["size"], item["rows"]
    if time.time() >= cutoff:
        return "waiting", 0, 0
    name = key(job)
    url = address(job)
    source = Path(folder) / (name + ".zip")
    for trial in range(3):
        if time.time() >= cutoff:
            return "waiting", 0, 0
        try:
            sha = request_archive(client, url, source)
            raw = read_minutes(source, job[1], job[2])
            size = source.stat().st_size
            if source.exists() and file.exists() and sha != digest(file):
                raise ValueError("已存在的档案与官方摘要不同")
            if not file.exists():
                source.replace(file)
            item = dict(
                symbol=job[0], start=job[1], end=job[2], url=url, sha256=sha, size=size, rows=len(raw.bars)
            )
            frozen(proof, item)
            time.sleep(0.25)
            return "ready", item["size"], item["rows"]
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
            if status in (403, 404, 418, 429) or trial == 2:
                print(name, status, type(exc).__name__, flush=True)
                return "failed", 0, 0
            time.sleep(3 * (trial + 1))
        except ValueError as exc:
            print(name, str(exc)[:90], flush=True)
            return "invalid", 0, 0


def acquire(year, workers, cutoff):
    assert 1 <= workers <= 2 and 2024 <= year <= 2026 and digest(OUT / "method.json") == SIGNATURE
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
