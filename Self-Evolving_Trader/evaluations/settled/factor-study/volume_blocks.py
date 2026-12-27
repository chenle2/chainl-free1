from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from tempfile import TemporaryDirectory
import re, sys, time, json, os
import httpx
from microstructure.transactions import request_archive
from microstructure.rate_depth import extract
from microstructure.rate_tape import extract_samples
from microstructure.watch import atomic_json
from sim.execution_prices import SampledPrices

E = Path("evaluations")
DST = E / "settled/carry-share/execution"


def partition(data, tape):
    past = defaultdict(set)
    for folder in sorted(E.rglob("depth-check")):
        for file in folder.glob("*.json"):
            if file.stem not in data:
                continue
            for trade in json.loads(file.read_text())["orders"]:
                if "bands" in trade:
                    past[file.stem].add(trade["time"])
    gaps = {"2026-10-07T06", "2026-10-07T12", "2026-10-07T18", "2026-10-09T00", "2026-05-01T06"}
    flagged = {"2026-10-08", "2026-01-14"}
    subset = defaultdict(list)
    for key, rows in data.items():
        for row in rows:
            _, ts, symbol, delta, price = row
            assert (
                key == symbol + "_" + ts[:10]
                and re.fullmatch(r"[A-Z0-9\u4e00-\u9fff]+USDT_\d{4}-\d{2}-\d{2}", key)
                and delta * price != 0.0
            )
            alternative = ts in past[key] or ts[:10] in flagged or ts[:13] in gaps
            if alternative == tape:
                subset[key].append(row)
    return dict(subset)


def run(source, label, kind, workers, seconds, until):
    tape = kind == "tape"
    assert kind in ("book", "tape") and workers in (1, 2, 3, 4) and seconds in (300, 900)
    state = DST / label
    state.mkdir(exist_ok=True)
    path = state / ("tape-check" if tape else "depth-check")
    path.mkdir(exist_ok=True)
    index = state / "orders.json"
    if index.exists():
        jobs = json.loads(index.read_text())
    else:
        data = json.loads((DST / (source + ".json")).read_text())
        jobs = data if tape else partition(data, False)
        assert all(re.fullmatch(r"[A-Z0-9\u4e00-\u9fff]+USDT_\d{4}-\d{2}-\d{2}", name) for name in jobs)
        atomic_json(index, jobs)
    print("begin", len(jobs), sum(map(len, jobs.values())), kind, flush=True)
    if not jobs:
        return
    endpoint = "aggTrades" if tape else "bookDepth"
    with (
        httpx.Client(
            timeout=httpx.Timeout(45.0, connect=10.0),
            trust_env=False,
            proxy=os.environ.get("CHAINL_MARKET_PROXY"),
        ) as client,
        TemporaryDirectory(prefix="chainl-archive-") as temp,
    ):

        def one(item):
            key, orders = item
            dest = path / (key + ".json")
            if dest.exists():
                cached = json.loads(dest.read_text())
                assert orders == cached["input"]
                return key, "known"
            if time.time() >= until:
                return key, "pending"
            file = Path(temp) / (key + ".zip")
            symbol = orders[0][2]
            day = key[-10:]
            url = f"https://data.binance.vision/data/futures/um/daily/{endpoint}/{symbol}/{symbol}-{endpoint}-{day}.zip"
            for attempt in range(3):
                if time.time() >= until:
                    return key, "pending"
                try:
                    checksum = request_archive(client, url, file)
                    found = (
                        extract_samples(file, orders, 0.05, seconds, (0, 60, 180), 50000.0)
                        if tape
                        else extract(file, orders)
                    )
                    record = dict(input=orders, orders=found, url=url, sha256=checksum)
                    if tape:
                        record.update(
                            fraction=0.05, curves=True, lags=[0, 60, 180], seconds=seconds, curve_usdt=50000.0
                        )
                    SampledPrices().add(record)
                    atomic_json(dest, record)
                    time.sleep(0.25 if tape else 0.55)
                    return key, "ok"
                except (ValueError, httpx.HTTPError) as exc:
                    status = (
                        exc.response.status_code
                        if isinstance(exc, httpx.HTTPStatusError)
                        else str(type(exc).__name__)
                    )
                    if status == 404 or attempt == 2:
                        print("failed", key, status, flush=True)
                        return key, "absent:" + str(status)
                    time.sleep((attempt + 1) * (30 if status in (429, 418) else 4))
                finally:
                    file.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            statuses = {}
            for k, (name, answer) in enumerate(pool.map(one, jobs.items()), 1):
                statuses[name] = answer
                if k % 50 == 0:
                    print("progress", k, len(jobs), flush=True)
            failed = {k: v for k, v in statuses.items() if v not in ("known", "ok", "pending")}
            print(
                "done",
                sum(x in ("known", "ok") for x in statuses.values()),
                "pending",
                sum(x == "pending" for x in statuses.values()),
                flush=True,
            )
            atomic_json(state / "failures.json", failed)
            print("finish", kind, len(jobs), len(failed), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
