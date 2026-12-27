from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd

from sim.basket import timestamp
from .transactions import request_archive
from .watch import atomic_json


def participation_curve(tape, fraction):
    return np.column_stack(
        (tape.quantity.to_numpy() * fraction, tape.price.to_numpy(), tape.transact_time.to_numpy())
    ).tolist()


def volume_price(tape, target, fraction):
    qty = tape.quantity.to_numpy() * fraction
    if not len(qty) or qty.sum() < abs(target):
        return None
    sizes = np.minimum(qty, np.maximum(0.0, abs(target) - (qty.cumsum() - qty)))
    last = np.flatnonzero(sizes > 0)[-1]
    return dict(
        stamp=int(tape.transact_time.iloc[last]) // 1000,
        quantity=float(qty.sum()),
        px=float(sizes @ tape.price.to_numpy() / abs(target)),
        fraction=fraction,
        source="aggTrades",
        curve=participation_curve(tape, fraction),
    )


def extract(file, orders, fraction):
    return extract_window(file, orders, fraction, 30)


def extract_window(file, orders, fraction, seconds):
    return extract_samples(file, orders, fraction, seconds, (0, 60, 180), None)


def extract_samples(file, orders, fraction, seconds, delays, capacity):
    if not delays or len(set(delays)) != len(delays) or any(lag not in (0, 60, 180) for lag in delays):
        raise ValueError("成交延迟不在对照组内或重复")
    if capacity is not None and not 0 < capacity < float("inf"):
        raise ValueError("保留成交金额须为正数")
    if not 1 <= seconds <= 900:
        raise ValueError("成交区间超出支持范围")
    if not 0 < fraction <= 1:
        raise ValueError("成交参与率超出范围")
    fields = ["transact_time", "quantity", "price", "is_buyer_maker"]
    windows = []
    for _, t, _, _, _ in orders:
        base = timestamp(t) * 1000
        if base % 3600000 == 3599000:
            windows.append((base - 30000, base + 1000))
        else:
            windows.extend((base + lag * 1000, base + (lag + seconds) * 1000) for lag in delays)
    parts = []
    with ZipFile(file) as archive, archive.open(archive.namelist()[0]) as stream:
        for chunk in pd.read_csv(stream, usecols=fields, chunksize=50000):
            if not chunk.transact_time.is_monotonic_increasing or chunk.is_buyer_maker.dtype != bool:
                raise ValueError("成交序列或方向异常")
            keep = np.zeros(len(chunk), dtype=bool)
            for begin, end in windows:
                i, j = chunk.transact_time.searchsorted([begin, end])
                keep[i:j] = True
            if keep.any():
                parts.append(chunk[keep])
    if not parts:
        raise ValueError("目标时段缺少成交")
    tape = pd.concat(parts, ignore_index=True)
    if not tape.transact_time.is_monotonic_increasing or not (tape[["price", "quantity"]] > 0).all().all():
        raise ValueError("成交记录存在缺失或时间错位")
    result = []
    for account, t, symbol, delta, reference in orders:
        start = timestamp(t) * 1000
        slots = {}
        partial = {}
        for lag in delays:
            if start % 3600000 == 3599000:
                lo, hi = start - 30000, start + 1000
            else:
                lo = start + lag * 1000
                hi = lo + seconds * 1000
            rows = tape[
                (tape.transact_time >= lo) & (tape.transact_time < hi) & (tape.is_buyer_maker == (delta < 0))
            ]
            if capacity is not None:
                if not 0 < reference < float("inf"):
                    raise ValueError("参考价格须为有效正数")
                required = max(abs(delta), capacity / reference)
                sizes = np.cumsum(rows.quantity.to_numpy() * fraction)
                rows = rows.iloc[: np.searchsorted(sizes, required) + 1]
            point = volume_price(rows, delta, fraction)
            if point:
                point["seconds"] = seconds
                slots[str(lag)] = point
            elif capacity is not None and len(rows):
                partial[str(lag)] = dict(
                    source="aggTrades",
                    seconds=seconds,
                    fraction=fraction,
                    curve=participation_curve(rows, fraction),
                )
        entry = dict(account=account, time=t, symbol=symbol, delta=delta, reference=reference, slots=slots)
        if partial:
            entry["partial_curves"] = partial
        result.append(entry)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--orders", type=Path, required=True)
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--fraction", type=float, default=0.05)
    cli.add_argument("--keys", nargs="+")
    cli.add_argument("--lags", type=int, nargs="+", default=[0, 60, 180])
    cli.add_argument("--curve-usdt", type=float)
    cli.add_argument("--seconds", type=int, default=30)
    args = cli.parse_args()
    inputs = json.loads(args.orders.read_text())
    root = args.state / "tape-check"
    root.mkdir(exist_ok=True, parents=True)
    with httpx.Client(timeout=50, trust_env=False) as client, TemporaryDirectory() as folder:
        path = Path(folder) / "tape.zip"
        for key in args.keys or inputs:
            signals = inputs[key]
            day, symbol = signals[0][1][:10], signals[0][2]
            if key != f"{symbol}_{day}" or not symbol.isalnum():
                raise ValueError("合约代号或日期不一致")
            dest = root / (key + ".json")
            if dest.is_file():
                saved = json.loads(dest.read_text())
                if (
                    saved["input"] == signals
                    and saved["fraction"] == args.fraction
                    and saved.get("curves")
                    and saved.get("seconds", 30) == args.seconds
                    and saved.get("lags", [0, 60, 180]) == args.lags
                    and saved.get("curve_usdt") == args.curve_usdt
                    and (args.curve_usdt is None or saved.get("retain_partial"))
                ):
                    continue
            url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{day}.zip"
            for i in range(3):
                try:
                    digest = request_archive(client, url, path)
                    orders = extract_samples(
                        path, signals, args.fraction, args.seconds, args.lags, args.curve_usdt
                    )
                    atomic_json(
                        dest,
                        dict(
                            input=signals,
                            url=url,
                            sha256=digest,
                            orders=orders,
                            fraction=args.fraction,
                            curves=True,
                            retain_partial=True,
                            seconds=args.seconds,
                            lags=args.lags,
                            curve_usdt=args.curve_usdt,
                        ),
                    )
                    print(key, len(orders), sum(len(v["slots"]) for v in orders), flush=True)
                    break
                except (httpx.HTTPError, ValueError):
                    if i == 2:
                        raise
                    time.sleep(4 * (i + 1))


if __name__ == "__main__":
    main()
