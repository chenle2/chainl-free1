from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np

from .watch import atomic_json, request
from sim.basket import timestamp, utc


def available(start, stop):
    meta = request("perp", "exchangeInfo", {})
    out = {}
    for row in meta["symbols"]:
        if row["quoteAsset"] != "USDT" or row["contractType"] != "PERPETUAL" or row["underlyingType"] != "COIN":
            continue
        if row["baseAsset"] in ("PAXG", "XAUT") or row["status"] not in ("TRADING", "SETTLING"):
            continue
        if row["onboardDate"] >= stop * 1000 or row["deliveryDate"] < start * 1000:
            continue
        filters = {v["filterType"]: v for v in row["filters"]}
        rule = filters["LOT_SIZE"]
        out[row["symbol"]] = dict(
            launch=int(row["onboardDate"]) // 1000,
            delivery=int(row["deliveryDate"]) // 1000,
            status=row["status"],
            tick=float(filters["PRICE_FILTER"]["tickSize"]),
            step=float(rule["stepSize"]),
            minimum=float(rule["minQty"]),
            notional=float(filters.get("MIN_NOTIONAL", {}).get("notional", 0)),
        )
    return out


def daily(symbol, start, end):
    params = dict(symbol=symbol, startTime=start * 1000, endTime=end * 1000 - 1, interval="1d", limit=499)
    for attempt in range(4):
        try:
            raw = request("perp", "klines", params)
            return [
                (
                    int(r[0]) // 1000,
                    float(r[1]),
                    float(r[2]),
                    float(r[3]),
                    float(r[4]),
                    float(r[7]),
                    float(r[10]),
                    int(r[8]),
                )
                for r in raw
                if int(r[6]) < end * 1000 and float(r[7]) > 0 and int(r[8]) > 0
            ]
        except Exception as exc:
            if attempt == 3:
                raise
            time.sleep(65 if "429" in str(exc) else (attempt + 1) * 4)
        finally:
            time.sleep(0.8)


def rankings(prices, symbols, dates, depth):
    result = []
    for k in range(91, len(dates) + 1):
        if k < len(dates) and utc(dates[k])[8:10] != "01":
            continue
        window = prices[k - 31 : k - 1, :, 4]
        liquid = np.isfinite(window).all(axis=0) & np.isfinite(prices[k - 91, :, 3])
        med = np.where(liquid, np.median(window, axis=0), 0.0)
        indices = np.argsort(-med, kind="stable")[:depth]
        if med[indices[-1]] <= 0:
            raise ValueError("流动性数据不足")
        result.append(
            dict(
                asof=utc(dates[k - 1] + 86400),
                source_end=utc(dates[k - 1]),
                symbols=[symbols[i] for i in indices],
                volume=[float(med[i]) for i in indices],
            )
        )
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--depth", type=int, default=40)
    args = cli.parse_args()
    if args.end > time.time() or not 91 <= (args.end - args.start) // 86400 <= 499:
        cli.error("需要 91 到 499 天已收盘数据")
    args.state.mkdir(parents=True, exist_ok=True)
    cache = args.state / "days"
    cache.mkdir(exist_ok=True)
    meta = available(args.start, args.end)
    symbols = sorted(meta)
    dates = np.arange(args.start, args.end, 86400)
    data = np.full((len(dates), len(symbols), 7), np.nan)

    def download(index):
        symbol = symbols[index]
        target = cache / f"{index}-{args.start}-{args.end}.json"
        if target.exists():
            doc = json.loads(target.read_text())
            if doc["symbol"] == symbol:
                return doc["history"]
        rows = daily(symbol, args.start, args.end)
        atomic_json(target, dict(symbol=symbol, history=rows))
        return rows

    failed = []
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {workers.submit(download, i): i for i in range(len(symbols))}
        for n, job in enumerate(as_completed(jobs), 1):
            index = jobs.pop(job)
            name = symbols[index]
            try:
                items = job.result()
                for stamp, *values in items:
                    if stamp >= meta[name]["delivery"]:
                        continue
                    if not args.start <= stamp < args.end or stamp % 86400:
                        raise ValueError("日期不一致")
                    data[(stamp - args.start) // 86400, index, :] = values
            except Exception as exc:
                failed.append(name)
                print("下载失败", name, str(exc)[:140], flush=True)
            if n % 50 == 0:
                print("日线", n, len(symbols), flush=True)
    rank = rankings(data, symbols, dates, args.depth)
    file = args.state / "daily.npz"
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, symbols=symbols, time=dates, data=data)
    os.replace(file.with_suffix(".tmp"), file)
    atomic_json(args.state / "pool.json", dict(meta=meta, failed=failed, cohorts=rank))
    print(
        "universe",
        len(symbols),
        sum(r["status"] == "SETTLING" for r in meta.values()),
        "failed",
        failed,
        "unique liquid",
        len(set().union(*(set(x["symbols"][:20]) for x in rank))),
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
