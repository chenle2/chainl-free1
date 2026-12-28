from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import os
import time
import httpx
import math
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.synchronized import collect
from sim import book_receipt
from pressure_audit import HOME
from pressure_restart_bars import NAMES, BASE, END
from pressure_restart_check import confirm
from pilot_order_policy import limits, choose, rank_orders

ROOT = Path("evaluations/live/pilot-eighty")
PLAN = HOME / "pilot-eighty-107.json"
KEY = "6621517c9db1b88ff14b32400f9dc31940477d7a8c49b467407ed34921b8c5be"
SPEC = read(PLAN)["design"]
VENUES = {"perp": "https://fapi.binance.com/fapi/v1", "spot": "https://api.binance.com/api/v3"}
SETTINGS = dict(
    amount="7.5",
    maximum="8",
    total="16",
    depth_ratio="5",
    slip="2",
    drift="25",
    spread="20",
    cushion="2",
    stop="0.04",
    take="0.08",
    fresh_ms=2500,
)
MODELS = list(range(len(SPEC["规则"])))


def stamp():
    return time.time_ns() // 1000000


def client():
    return httpx.Client(
        proxy=os.environ["CHAINL_MARKET_PROXY"],
        trust_env=False,
        timeout=httpx.Timeout(8.0),
        limits=httpx.Limits(max_keepalive_connections=4, max_connections=4),
    )


def metadata():
    data = {}
    with client() as io:
        for group, url in VENUES.items():
            args = {} if group == "perp" else {"showPermissionSets": "false"}
            response = io.get(url + "/exchangeInfo", params=args)
            response.raise_for_status()
            state = response.json()
            rules = {}
            for item in state["symbols"]:
                s = item["symbol"]
                if s not in NAMES or item["status"] != "TRADING":
                    continue
                if group == "perp" and (
                    item["contractType"] != "PERPETUAL" or "IOC" not in item["timeInForce"]
                ):
                    continue
                if group == "spot" and not item["isSpotTradingAllowed"]:
                    continue
                rules[s] = limits(item)
            assert len(rules) >= 16
            data[group] = dict(rules=rules, timestamp=stamp(), source=url + "/exchangeInfo")
    return data


def validate():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    assert BASE == SPEC["起点"] and SPEC["首次执行"] == BASE + 900 and END > SPEC["终点"]
    assert SPEC["资本"] == 80 and SPEC["总限额"] == 16 and SPEC["单日停机"] == 0.8


def policy():
    return digest(Path(__file__).with_name("pilot_order_policy.py"))


def choices(t, rules):
    base, row, ref = confirm(t, False)
    risky = dict(zip(NAMES, base["safety"]["8"]["flag"], strict=True))
    orders = choose(NAMES, base["targets"], MODELS, set(rules["spot"]["rules"]), risky)
    return orders, ref


def pre(t, write):
    validate()
    assert t % 3600 == 0 and BASE <= t < SPEC["终点"]
    path = ROOT / str(t) / "intent.json"
    due = t + 900
    if write and not path.exists():
        raw = metadata()
        queue, source = choices(t, raw)
        now = stamp()
        assert now < due * 1000
        frozen(
            path,
            dict(
                plan=KEY,
                when=t,
                issued=now,
                execute=due,
                rules=raw,
                settings=SETTINGS,
                watch=queue,
                original=source,
                policy=policy(),
                source=digest(Path(__file__)),
                paper=True,
            ),
        )
    record = read(path)
    choices_now, primary = choices(t, record["rules"])
    assert record["original"] == primary and record["watch"] == choices_now and record["plan"] == KEY
    assert (
        record["when"] == t
        and record["execute"] == due
        and record["issued"] < due * 1000
        and record["paper"] is True
    )
    assert (
        record["settings"] == SETTINGS
        and record["source"] == digest(Path(__file__))
        and record["policy"] == policy()
    )
    assert all(t * 1000 <= q["timestamp"] <= record["issued"] for q in record["rules"].values())
    print("80 USDT 方案", digest(path), round(due - record["issued"] / 1000.0, 2), choices_now["0"])
    return record, digest(path)


def witness(t, write):
    info, key = pre(t, False)
    file = ROOT / str(t) / "seen.json"
    if write and not file.exists():
        now = stamp()
        assert info["issued"] <= now < info["execute"] * 1000
        frozen(file, dict(issued=now, plan=KEY, decision=key))
    confirmation = read(file)
    assert confirmation["plan"] == KEY and confirmation["decision"] == key
    assert info["issued"] <= confirmation["issued"] < info["execute"] * 1000
    return info, digest(file)


def depth(io, request):
    group, name, when = request
    opened = stamp()
    try:
        reply = io.get(VENUES[group] + "/depth", params=dict(symbol=name, limit=100))
        received = stamp()
        reply.raise_for_status()
        book = reply.json()
        event = book.get("E")
        row = dict(boundary=when, time=received, symbol=name, book=book)
        if group == "perp":
            book_receipt.validate(row, when, name, received)
        else:
            for field, direction in [("bids", -1), ("asks", 1)]:
                prior = None
                for amount, size in book[field]:
                    px = float(amount)
                    if (
                        not 0.0 < px < math.inf
                        or not 0.0 < float(size) < math.inf
                        or (prior is not None and direction * (px - prior) <= 0)
                    ):
                        raise ValueError("盘口异常")
                    prior = px
                if prior is None:
                    raise ValueError("盘口为空")
            if float(book["bids"][0][0]) >= float(book["asks"][0][0]):
                raise ValueError("买卖价交叉")
        timely = received - opened <= SETTINGS["fresh_ms"] and (
            group == "spot" or -250 <= received - int(event) <= SETTINGS["fresh_ms"]
        )
        return dict(
            opened=opened, received=received, event=event, symbol=name, venue=group, book=book, timely=timely
        )
    except (ValueError, KeyError, httpx.HTTPError) as exc:
        return dict(
            opened=opened, received=stamp(), symbol=name, venue=group, timely=False, error=type(exc).__name__
        )


def pick(record, tapes):
    result = {}
    for variant in MODELS:
        exchange = "spot" if variant == 3 else "perp"
        rows = {r["symbol"]: r["book"] for r in tapes if r["timely"] and r["venue"] == exchange}
        rules = record["rules"][exchange]["rules"]
        queue = record["watch"][str(variant)]
        selected, failed = rank_orders(queue, rows, rules, SETTINGS, exchange == "spot")
        result[str(variant)] = dict(venue=exchange, orders=selected, skip=failed)
    return result


def sample(t, when, write):
    record, seen = witness(t, False)
    assert record["execute"] <= when <= SPEC["终点"]
    folder = ROOT / str(t)
    output = folder / f"books-{when}.json"

    def observe():
        queries = [(g, s, when) for g in ("perp", "spot") for s in NAMES if s in record["rules"][g]["rules"]]
        with client() as io, ThreadPoolExecutor(max_workers=4) as pool:
            tape = list(pool.map(lambda order: depth(io, order), queries))
        assert all(when * 1000 <= v["opened"] <= v["received"] < (when + 90) * 1000 for v in tape)
        return dict(
            at=when, sign=seen, rows=tape, recommended=pick(record, tape), source=digest(Path(__file__))
        )

    saved = collect(output, when, when + 70, observe) if write else read(output)
    assert saved["source"] == digest(Path(__file__)) and saved["sign"] == seen and saved["at"] == when
    assert saved["recommended"] == pick(record, saved["rows"])
    print("盘口记录", when, digest(output), sum(r["timely"] for r in saved["rows"]))
    print("双向选择", saved["recommended"]["0"])
    return saved


if __name__ == "__main__":
    cmd, t = sys.argv[1:3]
    if cmd == "pre":
        pre(int(t), True)
    elif cmd == "snap":
        sample(int(t), int(sys.argv[3]), True)
    else:
        raise ValueError(cmd)
