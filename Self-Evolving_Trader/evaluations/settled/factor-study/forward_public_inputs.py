from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from pilot_order_policy import limits
from pilot_public_book import VENUES
from pilot_venue_history import extract, fetch, mapping
from pressure_audit import HOME
from pressure_forward_market import NAMES, frame
from pressure_supplement import ALIAS

from microstructure.position_rest import COLUMNS, align
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

PLAN = HOME / "public-forecast-147.json"
KEY = "304cdaf3eeed386111ab1ecd61280a7b0fca121c50045f5bbd7892e4cf9b02c6"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/public-forecast-147")
HOUR = 3600


def now():
    return time.time_ns() // 1000000


def check(t):
    require(digest(PLAN) == KEY and t in SPEC["时点"], "观察时刻无效")
    require(all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items()), "冻结输入摘要变化")
    require(len(set(NAMES)) == 20 and all(s.isalnum() for s in NAMES), "标的名单异常")


def request(client, url, params):
    for attempt in range(3):
        try:
            result = client.get(url, params=params)
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(0.4 * (attempt + 1))
            continue
        if result.status_code >= 500 and attempt < 2:
            time.sleep(0.5 * (attempt + 1))
            continue
        result.raise_for_status()
        return result.json()
    raise ValueError("未能读取公开市场行情")


def rules(client):
    raw = request(client, VENUES["perp"] + "/exchangeInfo", {})
    eligible = {
        s["symbol"]: limits(s)
        for s in raw["symbols"]
        if s["symbol"] in NAMES
        and s["status"] == "TRADING"
        and s["contractType"] == "PERPETUAL"
        and "IOC" in s["timeInForce"]
    }
    raw = request(client, VENUES["spot"] + "/exchangeInfo", {"showPermissionSets": "false"})
    spot = {v["symbol"] for v in raw["symbols"] if v["status"] == "TRADING" and v["isSpotTradingAllowed"]}
    require(len(eligible) >= 16, "可核实的交易规则过少")
    return eligible, spot


def archive(t, symbol, spot, client):
    root = ROOT / str(t) / "inputs"
    f = root / (symbol + ".json")
    if f.exists():
        return digest(f)
    start = SPEC["前次"] - HOUR
    stop = t - HOUR
    require(start < stop <= now() / 1000 and stop - start <= 40 * HOUR, "行情预热时点错误")
    params = {
        "symbol": symbol,
        "period": "5m",
        "startTime": (start - 300) * 1000,
        "endTime": stop * 1000 - 1,
        "limit": 500,
    }
    observed = {}
    for column in COLUMNS:
        observed[column] = request(client, "https://fapi.binance.com/futures/data/" + column, params)
        time.sleep(0.14)
    qty = align(observed, start, stop).reshape(-1, 12, 6)
    valid = np.isfinite(qty) & (qty > 0)
    require((valid.sum(axis=1)[:, [0, 2, 3, 4]] >= 8).all(), f"{symbol} 持仓信息不足")
    cash = []
    target = ALIAS.get(symbol, symbol)
    if target in spot:
        cash = request(
            client,
            VENUES["spot"] + "/klines",
            {
                "symbol": target,
                "interval": "1h",
                "startTime": start * 1000,
                "endTime": stop * 1000 - 1,
                "limit": 100,
            },
        )
        require(all(start * 1000 <= q[0] < q[6] < stop * 1000 for q in cash), "现货时刻异常")
    days = []
    ticker = mapping(symbol)
    if ticker:
        end = t // 86400 * 86400 - 86400
        reply = fetch(client, ticker, end)
        if reply.status_code != 404:
            reply.raise_for_status()
            days = sorted(d for d in extract(ticker, end, reply.json()) if d >= end - 28 * 86400)
    received = now()
    require(received < t * 1000, "整点前未收到资料")
    frozen(
        f,
        {
            "symbol": symbol,
            "start": start,
            "stop": stop,
            "observations": observed,
            "spot": target,
            "candles": cash,
            "venue": ticker,
            "days": days,
            "received": received,
        },
    )
    return digest(f)


def capture(t, proxy):
    check(t)
    folder = ROOT / str(t)
    receipt = folder / "sources.json"
    if not receipt.exists():
        require(t - HOUR < time.time() < t, "当前未处于预备区间")
        with httpx.Client(timeout=8, proxy=proxy, trust_env=False) as client:
            terms, active = rules(client)
            with ThreadPoolExecutor(max_workers=2) as pool:
                files = dict(
                    zip(NAMES, pool.map(lambda s: archive(t, s, active, client), NAMES), strict=True)
                )
        issued = now()
        require(issued < t * 1000, "预备阶段过期")
        frozen(
            receipt,
            {
                "plan": KEY,
                "paper": True,
                "t": t,
                "issued": issued,
                "rules": terms,
                "files": files,
                "script": digest(Path(__file__)),
            },
        )
    proof = read(receipt)
    require(
        proof["plan"] == KEY and proof["issued"] < t * 1000 and proof["script"] == digest(Path(__file__)),
        "输入核验失败",
    )
    require(
        all(digest(folder / "inputs" / (s + ".json")) == h for s, h in proof["files"].items()),
        "行情条目已变更",
    )
    print("跨市场与持仓记录", proof["issued"], len(proof["files"]), len(proof["rules"]), flush=True)


def candles(client, name, start, stop, mark):
    require(
        start % 60 == stop % 60 == 0 and 0 < stop - start <= 1000 * 60 and stop * 1000 <= now(), "非完整分钟"
    )
    path = "/markPriceKlines" if mark else "/klines"
    rows = request(
        client,
        VENUES["perp"] + path,
        {
            "symbol": name,
            "interval": "1m",
            "startTime": start * 1000,
            "endTime": stop * 1000 - 1,
            "limit": (stop - start) // 60,
        },
    )
    if not mark:
        return frame(rows, start, stop)
    times = np.arange(start, stop, 60) * 1000
    np.testing.assert_array_equal([int(x[0]) for x in rows], times)
    np.testing.assert_array_equal([int(x[6]) for x in rows], times + 59999)
    bars = np.asarray([x[1:5] for x in rows], dtype=float)
    require(np.isfinite(bars).all() and (bars > 0).all(), "标记价格异常")
    require(
        (bars[:, 1] >= bars[:, [0, 3]].max(1)).all() and (bars[:, 2] <= bars[:, [0, 3]].min(1)).all(),
        "标记价格顺序错误",
    )
    return bars


if __name__ == "__main__":
    capture(int(sys.argv[1]), sys.argv[2])
