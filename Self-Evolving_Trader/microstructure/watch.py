from __future__ import annotations

import argparse
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from threading import Event, Thread
import time

from web import binance_feed, binance_spot

LOG = logging.getLogger(__name__)
COINS = frozenset(
    """BTC WBTC WBETH ETH YFI ZEC BNB BCH TAO QNT AAVE BNSOL GNO HYPE SOL LTC
DASH GIGGLE TRB COMP NMR LINK DCR GMX""".split()
)


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


def request(market, path, params):
    if market == "perp":
        return binance_feed._get("/fapi/v1/" + path, params)
    return binance_spot._get("/api/v3/" + path, params)


def listing(market):
    params = {} if market == "perp" else {"showPermissionSets": "false"}
    rows = request(market, "exchangeInfo", params)["symbols"]
    assets = {}
    for row in rows:
        if row["status"] != "TRADING" or row["quoteAsset"] != "USDT":
            continue
        if market == "perp":
            if (
                row["contractType"] != "PERPETUAL"
                or row["underlyingType"] != "COIN"
                or "Crypto" not in row["underlyingSubType"]
                or row["baseAsset"] in ("PAXG", "XAUT")
            ):
                continue
        elif not row["isSpotTradingAllowed"]:
            continue
        rules = {f["filterType"]: f for f in row["filters"]}
        lot = rules["LOT_SIZE"]
        assets[row["symbol"]] = dict(
            base=row["baseAsset"],
            tick=float(rules["PRICE_FILTER"]["tickSize"]),
            step=float(lot["stepSize"]),
            minimum=float(lot["minQty"]),
            notional=float(rules.get("MIN_NOTIONAL", {}).get("notional", 0)),
        )
    return assets


def snapshot(market, assets):
    tickers = request(market, "ticker/price", {})
    prices = {x["symbol"]: float(x["price"]) for x in tickers if x["symbol"] in assets}
    books = request(market, "ticker/bookTicker", {})
    now = int(time.time() * 1000)
    pairs = {}
    for row in books:
        symbol = row["symbol"]
        price = prices.get(symbol, 0.0)
        bid, ask = float(row["bidPrice"]), float(row["askPrice"])
        if 0 < price < math.inf and 0 < bid <= ask < math.inf:
            pairs[symbol] = (
                price,
                bid,
                ask,
                float(row["bidQty"]),
                float(row["askQty"]),
                int(row.get("time", now)),
            )
    return pairs


def ranks(market, assets, pairs, count):
    ordered = sorted(pairs, key=lambda x: (-pairs[x][0], x))
    if len(ordered) < count:
        raise ValueError("有效市场不足")
    if market == "perp":
        return {"perp": ordered[:count]}
    selected = [symbol for symbol in ordered if assets[symbol]["base"] in COINS]
    if len(selected) < count:
        raise ValueError("加密资产不足")
    return {"spot": ordered[:count], "crypto": selected[:count]}


def open_db(path):
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS cohorts(name TEXT PRIMARY KEY, ts INTEGER NOT NULL, symbols TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS quotes(
        ts INTEGER, symbol TEXT, price REAL, bid REAL, ask REAL, bid_qty REAL, ask_qty REAL,
        spot_rank INTEGER, crypto_rank INTEGER, PRIMARY KEY(ts,symbol)) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS quotes_market ON quotes(symbol,ts);
    """)
    if "book_ms" not in {row[1] for row in db.execute("PRAGMA table_info(quotes)")}:
        db.execute("ALTER TABLE quotes ADD COLUMN book_ms INTEGER")
    return db


def collect(db, root, market, assets, pairs, stamp, count, *, additional=()):
    current = ranks(market, assets, pairs, count)
    with db:
        db.executemany(
            "INSERT OR IGNORE INTO cohorts VALUES(?,?,?)",
            [(name, stamp, json.dumps(items)) for name, items in current.items()],
        )
        rows = list(db.execute("SELECT name,ts,symbols FROM cohorts"))
        fixed = {name: json.loads(items) for name, _, items in rows}
        if fixed.keys() != current.keys() or any(len(items) != count for items in fixed.values()):
            raise ValueError("固定样本数量与参数不同")
        symbols = set(additional).union(*fixed.values(), *current.values())
        active = {s: pairs[s] for s in sorted(symbols) if s in pairs}
        order = {name: {s: i for i, s in enumerate(items, 1)} for name, items in current.items()}
        db.executemany(
            "INSERT INTO quotes VALUES(?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    stamp,
                    s,
                    *values[:5],
                    order.get("spot", {}).get(s),
                    order.get("crypto", order.get("perp", {})).get(s),
                    values[5],
                )
                for s, values in active.items()
            ],
        )
        db.execute("DELETE FROM quotes WHERE ts < ?", (stamp - 14 * 86400000,))
    state = dict(
        asof_ms=stamp,
        fixed_since_ms=min(row[1] for row in rows),
        fixed=fixed,
        additional=sorted(additional),
        ranked=current,
        quotes=active,
        missing=sorted(symbols - active.keys()),
        market=market,
        rules={s: assets[s] for s in active},
        endpoint=binance_feed.BASE if market == "perp" else binance_spot._active_base,
    )
    atomic_json(root / "quotes.json", state)
    return state


def depth_symbols(root):
    state = json.loads((root / "quotes.json").read_text())
    if state["market"] != "perp":
        raise ValueError("整点盘口仅适用于永续合约")
    names = set(state["fixed"]["perp"]).union(state["additional"])
    return sorted(names)


def valid_depth(symbol, book, boundary):
    from sim.book_receipt import validate

    stamp = int(book["received"])
    if not 0 < boundary * 1000 - stamp <= 30000 or int(book["E"]) >= boundary * 1000:
        raise ValueError("估值盘口在整点之前的有效时段以外")
    validate(dict(symbol=symbol, time=stamp, boundary=boundary, book=book), boundary, symbol, stamp)


def capture_depth(root, names, boundary):
    def book(symbol):
        if time.time() >= boundary:
            return None
        data = request("perp", "depth", {"symbol": symbol, "limit": 50})
        result = dict(data, received=time.time_ns() // 1000000)
        valid_depth(symbol, result, boundary)
        return result

    folder = root / "depth"
    folder.mkdir(exist_ok=True)
    path = folder / f"{boundary}.json"
    books = json.loads(path.read_text()) if path.exists() else {}
    for symbol, stored in books.items():
        valid_depth(symbol, stored, boundary)
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {pool.submit(book, s): s for s in names if s not in books}
        for task in as_completed(tasks):
            symbol = tasks[task]
            try:
                result = task.result()
            except Exception:
                LOG.exception("深度采集失败 %s", symbol)
                continue
            if result is None or time.time() >= boundary:
                continue
            books[symbol] = result
            atomic_json(path, books)
    return sorted(set(names) - books.keys())


def depth_session(root, stop, boundary):
    attempts = 0
    while not stop.is_set() and time.time() < boundary:
        try:
            names = depth_symbols(root)
            attempts += 1
            missing = capture_depth(root, names, boundary)
            atomic_json(
                root / "depth-status.json",
                dict(
                    boundary=boundary,
                    attempts=attempts,
                    expected=len(names),
                    missing=missing,
                    completed_ms=time.time_ns() // 1000000,
                ),
            )
            if not missing:
                LOG.info("整点 %d 已保存 %d 个合约的盘口", boundary, len(names))
                return
            LOG.warning("整点 %d 尚缺盘口 %s", boundary, missing)
        except Exception:
            LOG.exception("整点 %d 深度采集未完成", boundary)
        stop.wait(min(1.0, max(0.0, boundary - time.time())))


def depth_worker(root, stop):
    # 价格轮询可能跨过整个采集区间，按独立的整点时钟启动。
    boundary = (int(time.time()) // 3600 + 1) * 3600
    while not stop.is_set():
        delay = boundary - 27 - time.time()
        if delay > 0:
            stop.wait(min(30.0, delay))
            continue
        depth_session(root, stop, boundary)
        boundary += 3600


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--market", choices=("perp", "spot"), default="spot")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.count <= len(COINS) or args.seconds < 5:
        parser.error("监控数量或采样间隔无效")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args.state.mkdir(parents=True, exist_ok=True)
    refresh = report = 0.0
    assets = {}
    if args.market == "perp" and not args.once:
        worker = Thread(target=depth_worker, args=(args.state, Event()), name="market-depth", daemon=True)
        worker.start()
    with closing(open_db(args.state / "quotes.sqlite3")) as db:
        while True:
            start = time.monotonic()
            try:
                if start >= refresh:
                    assets = listing(args.market)
                    refresh = start + 3600
                pairs = snapshot(args.market, assets)
                target = args.state / "additional.json"
                extra = json.loads(target.read_text()) if target.is_file() else []
                state = collect(
                    db,
                    args.state,
                    args.market,
                    assets,
                    pairs,
                    time.time_ns() // 1000000,
                    args.count,
                    additional=extra,
                )
                if start >= report or state["missing"]:
                    LOG.info("行情 %d 个，缺失 %s", len(state["quotes"]), state["missing"])
                    report = start + 600
                stamp = state["asof_ms"] // 1000
                boundary = (stamp // 3600 + 1) * 3600
                if args.market == "perp" and args.once and 0 < boundary - stamp <= 27:
                    capture_depth(args.state, depth_symbols(args.state), boundary)
            except Exception:
                if args.once:
                    raise
                LOG.exception("行情未更新，保留上一期记录")
            if args.once:
                return
            time.sleep(max(1, args.seconds - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
