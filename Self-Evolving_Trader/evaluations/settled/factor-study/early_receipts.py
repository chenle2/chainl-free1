from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import httpx, os, sys, time, csv
from cross_tapes import grouped, raw_archive, read, frozen, digest, POOLS, utc, timestamp, OUT
from check_early_hours import PLAN, EXPECTED


def universe():
    with (OUT / "suspicious-2023.csv").open(encoding="utf-8-sig") as f:
        days = sorted({r[1][:10] for r in list(csv.reader(f))[1:]})
    jobs = []
    for day in days:
        start = timestamp(day)
        names = set()
        for y in (2023, 2024):
            pool = read(POOLS[y] / "pool.json")
            bounds = read(POOLS[y] / "bars.json")
            for row in pool["cohorts"]:
                event = timestamp(row["asof"])
                if row["asof"][:7] != day[:7] and not 0 < event - start <= 40 * 86400:
                    continue
                for s in row["symbols"][:20]:
                    if bounds[s]["start"] <= start and bounds[s]["end"] >= start + 86400 - 3600:
                        names.add(s)
        jobs.extend((s, day) for s in sorted(names))
    assert len(set(jobs)) == len(jobs)
    return jobs


def main(cutoff):
    assert digest(PLAN) == EXPECTED
    actions = universe()
    print("数量", len(actions), flush=True)
    proof = []
    frozen(
        OUT / "raw-2023-plan.json",
        dict(source=digest(OUT / "suspicious-2023.csv"), calendar=[list(k) for k in actions]),
    )
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=httpx.Timeout(55.0, connect=8.0), trust_env=False
        ) as c,
        ThreadPoolExecutor(max_workers=2) as workers,
    ):

        def obtain(args):
            s, d = args
            if time.time() >= cutoff:
                return None
            try:
                path, meta = raw_archive(c, s, d)
                if time.time() >= cutoff:
                    return None
                agg = grouped(c, s, d)
                return [s, d, meta, agg]
            except (ValueError, httpx.HTTPError, AssertionError) as e:
                print("异常", s, d, type(e).__name__, str(e)[:111], flush=True)
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code in (403, 418, 429):
                    raise
                return None

        for r in workers.map(obtain, actions):
            if r is None:
                continue
            proof.append(r)
            if len(proof) % 10 == 0:
                print(len(proof), r[1], flush=True)
    print(len(proof), len(actions))
    if len(proof) == len(actions):
        frozen(OUT / "raw-2023-receipts.json", proof)
        print(digest(OUT / "raw-2023-receipts.json"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
