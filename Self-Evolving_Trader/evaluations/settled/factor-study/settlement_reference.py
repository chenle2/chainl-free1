from __future__ import annotations

import csv
import io
from pathlib import Path
from zipfile import ZipFile
import os
import time
import numpy as np
import httpx

from sim.basket import timestamp, utc
from sim.group_ledger import frozen
from microstructure.transactions import request_archive

LOCATION = Path("evaluations/settled/factor-study/settlement")
WHEN = timestamp("2026-06-23T09:00:00Z")
ASSET = "TONUSDT"


def download(client, kind, period):
    root = f"https://data.binance.vision/data/futures/um/daily/{kind}/{ASSET}/{period}"
    file = f"{ASSET}-{period}-2026-06-23.zip"
    path = LOCATION / (kind + "-" + file)
    try:
        checksum = request_archive(client, root + "/" + file, path)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code not in (403, 404):
            raise
        return dict(url=root + "/" + file, status=exc.response.status_code), None
    with ZipFile(path) as temp:
        (name,) = temp.namelist()
        with temp.open(name) as stream:
            readings = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
            rows = np.array([r[:9] for r in readings if r[0].isdecimal()], dtype=float)
    rows[:, 0] /= 1000
    keep = rows[(rows[:, 0] >= WHEN - 1800) & (rows[:, 0] < WHEN)]
    if not len(keep):
        return dict(url=root + "/" + file, status="no ticks", sha256=checksum), None
    freq = 1 if period == "1s" else 60
    if not np.array_equal(keep[:, 0], np.arange(WHEN - 1800, WHEN, freq)):
        raise ValueError("自动结算前价格时间不连续")
    if not np.isfinite(keep).all() or keep[:, 1:5].min() <= 0:
        raise ValueError("无效的自动结算价格")
    summary = dict(
        url=root + "/" + file,
        status=200,
        sha256=checksum,
        rows=len(keep),
        last_close=keep[-1, 4],
        lowest_mean=keep[:, 3].mean(),
        highest_mean=keep[:, 2].mean(),
        close_mean=keep[:, 4].mean(),
        reported_samples=int(keep[:, 8].sum()),
    )
    current = rows[rows[:, 0] == WHEN]
    if len(current):
        summary.update(after_open=current[0, 1], after_close=current[0, 4], after_volume=current[0, 5])
    return summary, keep


def main():
    LOCATION.mkdir(parents=True, exist_ok=True)
    info = {}
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=30, trust_env=False) as client:
        for kind, period in [
            ("indexPriceKlines", "1s"),
            ("indexPriceKlines", "1m"),
            ("markPriceKlines", "1m"),
            ("klines", "1m"),
        ]:
            result, data = download(client, kind, period)
            print(
                kind,
                period,
                result.get("status"),
                result.get("last_close"),
                result.get("reported_samples"),
                flush=True,
            )
            info[kind + "-" + period] = result
            time.sleep(0.45)
    source = info["indexPriceKlines-1m"]
    if source["status"] == 200 and source["reported_samples"] == 1800:
        print(
            "interval", source["lowest_mean"], source["highest_mean"], source["close_mean"], "quote", 1.5901
        )
    frozen(
        LOCATION / "verified.json",
        dict(
            time=utc(WHEN),
            contract=ASSET,
            feeds=info,
            announcement="https://www.binance.com/en-TR/square/post/335206859190945",
            settlement="https://www.binance.com/en/support/faq/detail/dd60dfbf654d4055aa6b217ea6d5ddba",
        ),
    )


if __name__ == "__main__":
    main()
