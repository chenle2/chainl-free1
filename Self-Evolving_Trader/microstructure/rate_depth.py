from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import httpx
import pandas as pd

from .depth_integrity import inspect_depth, rejected_levels
from .transactions import request_archive
from .watch import atomic_json


def extract(path, order):
    df = pd.read_csv(path, compression="zip")
    df["ts"] = (
        pd.to_datetime(df["timestamp"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")
    ) // pd.Timedelta(seconds=1)
    level = df[df.percentage.abs() <= 1.0]
    result = []
    for name, t, symbol, quantity, ref in order:
        when = datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc)
        stamp = int(when.timestamp())
        slots = {}
        bands = {}
        failures = {}
        for lag in (0, 60, 180):
            if when.second == 59:
                part = level[(level.ts <= stamp) & (level.ts >= stamp - 45)]
                used = part.ts.max()
            else:
                earliest = stamp + lag
                part = level[(level.ts >= earliest) & (level.ts < earliest + 31)]
                used = part.ts.min()
            if pd.isna(used):
                continue
            levels = part[(part.ts == used) & (part.depth > 0) & (part.notional > 0)]
            sides = dict(bids=[], asks=[])
            for r in levels.iloc[levels.percentage.abs().argsort()].itertuples():
                if not r.percentage:
                    continue
                entry = dict(
                    stamp=int(used),
                    px=float(r.notional / r.depth),
                    quantity=float(r.depth),
                    band=abs(float(r.percentage)),
                )
                sides["asks" if r.percentage > 0 else "bids"].append(entry)
                if r.percentage * quantity > 0 and r.depth >= abs(quantity):
                    slots.setdefault(str(lag), entry)
            problem = inspect_depth(sides)
            if problem:
                failures[str(lag)] = problem
                slots.pop(str(lag), None)
            bands[str(lag)] = sides
        order_data = dict(
            account=name, time=t, symbol=symbol, delta=quantity, reference=ref, slots=slots, bands=bands
        )
        if failures:
            order_data["excluded_bands"] = failures
        result.append(order_data)
    return result


def reuse(verified, orders):
    by_order = {}
    for entry in verified.values():
        for row in entry["orders"]:
            key = row["time"], row["symbol"], row["delta"] > 0
            by_order.setdefault(key, []).append((entry, row))
    restored = []
    origin = None
    for account, t, symbol, delta, ref in orders:
        records = by_order.get((t, symbol, delta > 0), [])
        matches = [
            (old, row)
            for old, row in records
            if len(row["slots"]) == 3
            and not rejected_levels(row)
            and all(
                item["quantity"] >= abs(delta) and (item["band"] <= 0.2 or abs(delta) >= abs(row["delta"]))
                for item in row["slots"].values()
            )
        ]
        if not matches:
            return None
        entry, source = matches[0]
        if origin and origin["sha256"] != entry["sha256"]:
            return None
        origin = entry
        restored.append(dict(source, account=account, delta=delta, reference=ref))
    if not origin:
        return None
    return dict(input=orders, url=origin["url"], sha256=origin["sha256"], orders=restored)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--orders", type=Path, required=True)
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--reuse", type=Path, nargs="*", default=[])
    args = cli.parse_args()
    caches = [json.loads((folder / "depth-results.json").read_text())["verified"] for folder in args.reuse]
    root = args.state / "depth-check"
    root.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.orders.read_text())
    failed = []
    with httpx.Client(timeout=30, trust_env=False) as client, TemporaryDirectory() as folder:
        path = Path(folder) / "snapshot.zip"
        for index, (key, signals) in enumerate(jobs.items(), 1):
            day = signals[0][1][:10]
            symbol = signals[0][2]
            target = root / (key + ".json")
            if target.exists() and json.loads(target.read_text()).get("input") == signals:
                continue
            previous = {i: cache[key] for i, cache in enumerate(caches) if key in cache}
            existing = reuse(previous, signals)
            if existing:
                atomic_json(target, existing)
                continue
            url = f"https://data.binance.vision/data/futures/um/daily/bookDepth/{symbol}/{symbol}-bookDepth-{day}.zip"
            for i in range(3):
                try:
                    digest = request_archive(client, url, path)
                    orders = extract(path, signals)
                    atomic_json(target, dict(input=signals, url=url, sha256=digest, orders=orders))
                    break
                except (httpx.HTTPError, ValueError) as error:
                    if i == 2:
                        failed.append(key)
                        print(key, str(error)[:120], flush=True)
                    else:
                        time.sleep(3 * (i + 1))
            if index % 25 == 0:
                print("processed", index, len(jobs), len(failed), flush=True)
            time.sleep(0.35)
    output = {key: json.loads((root / (key + ".json")).read_text()) for key in jobs if key not in failed}
    atomic_json(args.state / "depth-results.json", dict(verified=output, failed=failed))
    print("checked", len(output), "failed", len(failed))


if __name__ == "__main__":
    main()
