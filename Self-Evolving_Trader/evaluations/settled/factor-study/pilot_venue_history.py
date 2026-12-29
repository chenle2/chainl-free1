from __future__ import annotations

import argparse
import csv
import hashlib
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

OUTPUT = HOME / "venue-history-144"
PLAN = OUTPUT.with_suffix(".json")
KEY = "49324d2d03d9b5ec7c8bf40cef1f36118a9c2414a2671f666080608212760b7d"
SPEC = read(PLAN)["design"]
SOURCES = HOME / "sparse-pilot-111"
ENDPOINT = "https://api.upbit.com/v1/candles/days"
DAY = 86400


def calendar():
    source = SOURCES / "assets.csv"
    require(
        digest(PLAN) == KEY and digest(source) == read(SOURCES / "proof.json")["files"]["assets.csv"],
        "原始合约表变化",
    )
    requests = defaultdict(set)
    names = defaultdict(set)
    with source.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            year, month, other = int(r["年"]), int(r["月"]), int(r["递补"])
            names[year, month, other].add(r["合约"])
    require(len(names) == 72 and all(len(v) == 20 for v in names.values()), "合约范围不完整")
    for (year, month, _), symbols in names.items():
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        end = (start + timedelta(days=32)).replace(day=1)
        lower = int(start.timestamp()) - DAY * (SPEC["延迟日"] + SPEC["窗口"])
        upper = min(int(end.timestamp()), SPEC["数据截止"]) - DAY * (1 + SPEC["延迟日"])
        for s in symbols:
            requests[s].update(range(lower, upper, DAY))
    return requests


def mapping(name):
    require(name.endswith("USDT") and name.isalnum(), "标的代码不合法")
    ticker = name[:-4].removeprefix("1000")
    if not ticker.isascii() or ticker in SPEC["未知"]:
        return None
    return "KRW-" + ticker


def fetch(client, symbol, end):
    until = datetime.fromtimestamp(end, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for i in range(4):
        time.sleep(SPEC["间隔"])
        try:
            response = client.get(ENDPOINT, params={"market": symbol, "count": SPEC["页长"], "to": until})
        except httpx.TransportError:
            if i == 3:
                raise
            time.sleep(2**i)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(max(2 ** (i + 1), int(response.headers.get("retry-after", "0"))))
            continue
        return response
    raise ValueError("历史日线请求未完成")


def extract(symbol, end, candles):
    require(isinstance(candles, list) and len(candles) <= SPEC["页长"], "日线记录格式异常")
    last = end
    days = []
    for v in candles:
        date = datetime.fromisoformat(v["candle_date_time_utc"]).replace(tzinfo=timezone.utc)
        t = int(date.timestamp())
        require(v["market"] == symbol and t % DAY == 0 and t < last, "日线标的或时间异常")
        require(float(v["trade_price"]) > 0 and float(v["candle_acc_trade_volume"]) > 0, "成交量或收盘价异常")
        days.append(t)
        last = t
    return days


def capture(client, name, requested):
    symbol = mapping(name)
    outstanding = set(requested)
    days = set()
    receipts = []
    while symbol and outstanding:
        end = max(outstanding) + DAY
        response = fetch(client, symbol, end)
        receipts.append(
            {
                "end": end,
                "status": response.status_code,
                "digest": hashlib.sha256(response.content).hexdigest(),
            }
        )
        if response.status_code == 404 and response.json().get("error", {}).get("name") in (
            404,
            "404",
            "market_not_found",
        ):
            break
        response.raise_for_status()
        records = extract(symbol, end, response.json())
        if not records:
            break
        days.update(requested.intersection(records))
        outstanding = {t for t in outstanding if t < min(records)}
    return {"name": name, "market": symbol, "receipts": receipts, "days": sorted(days), "plan": KEY}


def main(proxy):
    root = OUTPUT / "public"
    required = calendar()
    files = {}
    count = Counter()
    with httpx.Client(timeout=10, trust_env=False, proxy=proxy) as client:
        for name, requested in sorted(required.items()):
            path = root / (name + ".json")
            if not path.is_file():
                frozen(path, capture(client, name, requested))
            item = read(path)
            require(
                item["plan"] == KEY and item["name"] == name and item["market"] == mapping(name),
                "数据来源变化",
            )
            require(set(item["days"]) <= requested, "日期超出范围")
            files[path.name] = digest(path)
            count["matched"] += int(bool(item["days"]))
            count["tradeDays"] += len(item["days"])
            count["days"] += len(requested)
            count["requests"] += len(item["receipts"])
            count["unknown"] += int(item["market"] is None)
            if len(files) % 25 == 0:
                print("日线进度", len(files), dict(count), flush=True)
    frozen(
        root / "proof.json",
        {
            "plan": KEY,
            "source": digest(Path(__file__)),
            "endpoint": ENDPOINT,
            "counts": dict(count),
            "files": files,
        },
    )
    print("日线核对", len(files), dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy")
    main(parser.parse_args().proxy)
