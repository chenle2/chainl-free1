from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import time

from .watch import atomic_json, listing, request


def midnight(day):
    return 1000 * int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp())


def daily(symbol, dates):
    start = midnight(min(dates)) - 86400000
    end = midnight(max(dates)) - 1
    params = dict(symbol=symbol, startTime=start, endTime=end, interval="1d", limit=99)
    for attempt in range(3):
        try:
            items = request("perp", "klines", params)
            return {
                datetime.fromtimestamp((int(row[6]) + 1) / 1000, timezone.utc).date().isoformat(): float(row[4])
                for row in items
                if row[6] + 1 in {midnight(d) for d in dates}
            }
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(65 if "429" in str(exc) else 5)
        finally:
            time.sleep(0.65)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--dates", type=date.fromisoformat, required=True, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (max(args.dates) - min(args.dates)).days >= 99 or midnight(max(args.dates)) > time.time_ns() // 1000000:
        p.error("只支持 99 天内的完整历史日线")
    live = json.loads((args.state / "quotes.json").read_text())["fixed"]["perp"]
    active = listing("perp")
    prices = {}
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(daily, s, args.dates): s for s in active}
        for job in as_completed(jobs):
            s = jobs[job]
            try:
                prices[s] = job.result()
            except Exception as exc:
                logging.warning("日线读取失败 %s %s", s, exc)
                failures.append(s)
            if len(prices) % 100 == 0:
                print("processed", len(prices), flush=True)
    comparisons = {}
    for stamp in sorted(args.dates):
        day = stamp.isoformat()
        rank = sorted([(v[day], s) for s, v in prices.items() if day in v and v[day] > 0], reverse=True)
        head = [s for _, s in rank[:20]]
        comparisons[day] = dict(
            available=len(rank),
            top=head,
            prices=dict((s, px) for px, s in rank[:28]),
            current_only=sorted(set(live) - set(head)),
            then_only=sorted(set(head) - set(live)),
        )
        print(day, len(head), comparisons[day]["current_only"], comparisons[day]["then_only"], flush=True)
    atomic_json(
        args.output,
        dict(scope="current_tradable_contracts", live=live, failures=failures, comparisons=comparisons),
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
