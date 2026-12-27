from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import httpx
import numpy as np

from sim.basket import timestamp, utc
from sim.rotation_select import shift
from microstructure.watch import atomic_json


def recover(client, root, symbol, period):
    start = timestamp(period + "-01")
    end = shift(start, 1)
    options = dict(pair=symbol, interval="1h", startTime=1000 * start, endTime=1000 * end - 1, limit=1000)
    response = client.get("https://fapi.binance.com/fapi/v1/indexPriceKlines", params=options)
    rows = response.raise_for_status().json()
    at = np.arange(start, end, 3600)
    if not np.array_equal([r[0] for r in rows], at * 1000):
        raise ValueError("指数开盘时间有缺口")
    if not np.array_equal([r[6] for r in rows], at * 1000 + 3599999):
        raise ValueError("指数收盘时间有误")
    price = np.asarray([r[1:5] for r in rows], dtype=float)
    if not np.isfinite(price).all() or price.min() <= 0:
        raise ValueError("指数数值有误")
    if (price.max(axis=1) != price[:, 1]).any() or (price.min(axis=1) != price[:, 2]).any():
        raise ValueError("指数最高价或最低价有误")
    data = root / f"{symbol}-1h-{period}.json"
    data.write_bytes(response.content)
    print(symbol, period, len(rows), flush=True)
    return dict(url=str(response.request.url), first=utc(start), end=utc(end), size=len(rows),
                sha256=hashlib.sha256(response.content).hexdigest(), file=data.name)


def main():
    root = Path("evaluations/settled/factor-study/index")
    manifest = json.loads((root / "manifest.json").read_text())
    report = {}
    with httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), timeout=20, trust_env=False) as client:
        for name,row in manifest.items():
            if "error" not in row:
                continue
            if "404" not in row["error"]:
                raise ValueError(row["error"])
            asset, period = name.removesuffix(".zip").split("-1h-")
            report[name] = recover(client, root, asset, period)
    atomic_json(root / "fallback.json", report)


if __name__=="__main__":
    main()
