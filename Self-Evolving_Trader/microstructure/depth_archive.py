from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import httpx
import pandas as pd

from .transactions import request_archive
from .watch import atomic_json
from sim.basket import timestamp, utc


def book_file(root, start, symbol):
    return root / "trades" / str(start) / (symbol + ".depth.json")


def summarize(archive, start, hours):
    df = pd.read_csv(archive, compression="zip")
    dates = pd.to_datetime(df.timestamp, utc=True)
    df["ts"] = (dates - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    subset = df[(df.ts >= start - 60) & (df.ts < start + hours * 3600)]
    output = {}
    for i in range(hours + 1):
        boundary = start + i * 3600
        before = subset[(subset.ts < boundary) & (subset.ts >= boundary - 45)]
        slots = {"mark": before.ts.max()}
        for name, lag in (("early", 0), ("middle", 30), ("open", 60), ("late", 180)):
            possible = subset[(subset.ts >= boundary + lag) & (subset.ts < boundary + lag + 31)]
            slots[name] = possible.ts.min()
        result = {}
        for key, ts in slots.items():
            if pd.isna(ts):
                continue
            values = subset[subset.ts == ts]
            levels = {"sell": [], "buy": []}
            for r in values.itertuples():
                if float(r.depth) <= 0 or float(r.notional) <= 0 or abs(float(r.percentage)) > 1.0:
                    continue
                entry = dict(
                    percent=abs(float(r.percentage)),
                    qty=float(r.depth),
                    price=float(r.notional) / float(r.depth),
                )
                levels["buy" if r.percentage > 0 else "sell"].append(entry)
            for side in levels:
                levels[side].sort(key=lambda v: v["percent"])
            result[key] = dict(time=int(ts), **levels)
        output[str(boundary)] = result
    return output


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--starts", type=timestamp, required=True, nargs="+")
    cli.add_argument("--hours", type=int, default=5)
    args = cli.parse_args()
    root = args.state
    symbols = json.loads((root / "quotes.json").read_text())["fixed"]["perp"]
    with httpx.Client(trust_env=False, timeout=35) as client, TemporaryDirectory() as path:
        for start in args.starts:
            day = utc(start)[:10]
            for symbol in symbols:
                target = book_file(root, start, symbol)
                if target.is_file() and json.loads(target.read_text()).get("delays") == [0, 30, 60, 180]:
                    continue
                target.parent.mkdir(exist_ok=True, parents=True)
                url = f"https://data.binance.vision/data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{day}.zip"
                tmp = Path(path) / "depth.zip"
                for attempt in range(3):
                    try:
                        digest = request_archive(client, url, tmp)
                        break
                    except (httpx.HTTPError, ValueError):
                        if attempt == 2:
                            raise
                        time.sleep(5)
                points = summarize(tmp, start, args.hours)
                atomic_json(target, dict(url=url, digest=digest, points=points, delays=[0, 30, 60, 180]))
                print(
                    day,
                    symbol,
                    sum(int("mark" in item) + int("open" in item) for item in points.values()),
                    flush=True,
                )


if __name__ == "__main__":
    main()
