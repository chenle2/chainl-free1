from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path
import time

from .funding import connect, refresh
from .history import synchronize
from .watch import atomic_json
from sim.basket import timestamp


def ranges(cohorts, top, begin, end):
    windows = defaultdict(list)
    for i, row in enumerate(cohorts):
        first = timestamp(row["asof"])
        if first < begin or first >= end:
            continue
        stop = timestamp(cohorts[i + 1]["asof"]) if i + 1 < len(cohorts) else end
        for name in row["symbols"][:top]:
            windows[name].append((first - 40 * 86400, min(stop, end)))
    return {s: (min(x[0] for x in v), max(x[1] for x in v)) for s, v in windows.items()}


def store(path, symbol, window):
    start, stop = window
    for i in range(3):
        try:
            result = synchronize(path, "perp", symbol, "1h", start, stop)
            if not result:
                raise ValueError("无历史数据")
            return result
        except Exception as exc:
            if i == 2:
                raise
            time.sleep(65 if "429" in str(exc) else 6)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--top", type=int, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    root = args.state
    path = root / "bars-1h.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(path)
    pool = json.loads((root / "pool.json").read_text())
    windows = ranges(pool["cohorts"], args.top, args.start, args.end)
    progress = {}
    print(len(windows), "contracts", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {workers.submit(store, path, s, window): s for s, window in windows.items()}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                v = job.result()
                progress[name] = v
            except Exception as exc:
                print(name, str(exc), flush=True)
                progress[name] = {"error": str(exc)}
            if len(progress) % 5 == 0:
                print("hours", len(progress), flush=True)
            atomic_json(root / "bars.json", progress)
    with closing(connect(root)) as db:
        for symbol, (lo, hi) in windows.items():
            for i in range(3):
                try:
                    refresh(db, [symbol], lo * 1000, hi * 1000)
                    break
                except Exception as exc:
                    if i < 2:
                        time.sleep(60 if "429" in str(exc) else 4)
                    else:
                        progress[symbol]["funding_error"] = str(exc)
    atomic_json(root / "bars.json", progress)
    print("errors", [s for s, x in progress.items() if x.get("error") or x.get("funding_error")], flush=True)


if __name__ == "__main__":
    main()
