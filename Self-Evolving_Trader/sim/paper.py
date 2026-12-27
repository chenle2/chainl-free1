from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import logging
import math
import os
import statistics
from pathlib import Path
import time

from microstructure.funding import connect, read_rates
from microstructure.history import update
from microstructure.watch import atomic_json, request
from .basket import load_panel, readonly, timestamp, utc
from . import book_receipt
from .signals import targets

HOUR = 3600
LOG = logging.getLogger(__name__)


def fee_price(bid, ask, direction, costs):
    mid = (bid + ask) / 2
    spread = max((ask - bid) / 2, mid * costs["spread"] / 20000)
    return (mid + direction * spread) * (1 + direction * costs["slippage"] / 10000)


def executable(book, quantity, costs):
    bids, asks = book["bids"], book["asks"]
    if not bids or not asks or not 0 < float(bids[0][0]) < float(asks[0][0]):
        raise ValueError("订单簿无有效报价")
    direction = 1 if quantity > 0 else -1
    need = abs(quantity)
    total = 0.0
    for px, qty in asks if direction > 0 else bids:
        size = min(need, float(qty))
        total += size * float(px)
        need -= size
        if need < 1e-10:
            break
    if need >= 1e-10:
        raise ValueError("订单簿可见深度不足")
    average = total / abs(quantity)
    floor = fee_price(float(bids[0][0]), float(asks[0][0]), direction, costs)
    actual = average * (1 + direction * costs["slippage"] / 10000)
    return max(actual, floor) if direction > 0 else min(actual, floor)


def liquidation(position, quote, costs):
    qty = position["qty"]
    if qty == 0:
        return position["cash"]
    price = fee_price(quote[1], quote[2], -1 if qty > 0 else 1, costs)
    return position["cash"] + qty * price - abs(qty) * price * costs["commission"] / 10000


def apply_fill(pos, symbol, target, book, rules, notional, costs, stamp, *, trim=False):
    current = pos["qty"]
    if (current * target > 0 and not trim) or (current == 0 and target == 0):
        return None
    step = rules["step"]
    mid = (float(book["asks"][0][0]) + float(book["bids"][0][0])) / 2
    new = round(math.floor(notional / mid / step) * step * target, 12)
    if target and (abs(new) < rules["minimum"] or abs(new) * mid < rules["notional"]):
        raise ValueError("模拟订单低于交易单位")
    if trim and current * target > 0 and abs(new) >= abs(current):
        return None
    return book_fill(pos, symbol, new, target, book, costs, stamp)


def book_fill(pos, symbol, new, target, book, costs, stamp):
    current = pos["qty"]
    delta = new - current
    if abs(delta) < 1.0e-10:
        return None
    price = executable(book, delta, costs)
    fee = abs(delta) * price * costs["commission"] / 10000
    increasing = new * current > 0 and abs(new) > abs(current)
    closed = 0.0 if increasing else (current - new if new * current > 0 else current)
    realized = (price - pos["entry"]) * closed - fee
    pos["cash"] -= price * delta + fee
    if increasing:
        pos["entry"] = (pos["entry"] * current + price * delta) / new
    elif new * current <= 0:
        pos["entry"] = price if new else 0.0
    pos["qty"] = new
    pos["fees"] += fee
    pos["realized"] += realized
    pos["fills"] += 1
    return dict(
        symbol=symbol, ts=stamp, quantity=delta, price=price, fee=fee, target=target, realized=realized
    )


def managed_fill(pos, symbol, allocation, book, rules, notional, costs, stamp):
    old = pos["qty"]
    mid = (float(book["asks"][0][0]) + float(book["bids"][0][0])) / 2
    weight = allocation["weights"][symbol]
    if allocation.get("rate") and allocation.get("reinvest"):
        base = allocation["position_base"]
        if not math.isfinite(base) or base != max(notional, allocation["equity"]):
            raise ValueError("再投入的资金与账户净值不符")
        notional = base
    if not -1 <= weight <= 1:
        raise ValueError("仓位权重越界")
    if symbol in allocation.get("preserve_units", ()):
        permitted = abs(weight) * notional * (1 + min(allocation["threshold"], 0.01))
        if abs(old) * mid <= permitted:
            return None
    size = round(math.floor(abs(weight) * notional / mid / rules["step"]) * rules["step"], 12)
    if size < rules["minimum"] or size * mid < rules["notional"]:
        size = 0.0
    new = math.copysign(size, weight)
    diff = round(abs(new - old), 12)
    reducing = old * new >= 0 and abs(new) < abs(old)
    enforce_notional = new and not (allocation.get("rate") and reducing)
    if diff < rules["minimum"] or (enforce_notional and diff * mid < rules["notional"]):
        return None
    if (
        not allocation["restore"]
        and old * new >= 0
        and abs(old) * mid <= notional * 1.2
        and diff * mid < notional * allocation["threshold"]
    ):
        return None
    if allocation.get("rate"):
        participation = diff * mid / max(1.0, allocation["volume"][symbol] * 0.001)
        costs = dict(costs, slippage=costs["slippage"] * (1 + math.sqrt(participation)))
    fill = book_fill(pos, symbol, new, weight, book, costs, stamp)
    if fill and allocation.get("rate"):
        fill["reduce_only"] = reducing
    return fill


def last_quotes(root, cutoff):
    with closing(readonly(root / "quotes.sqlite3")) as db:
        rows = db.execute(
            """SELECT ts,symbol,price,bid,ask,bid_qty,ask_qty,book_ms FROM quotes
                             WHERE ts=(SELECT MAX(ts) FROM quotes WHERE ts<?)""",
            (cutoff * 1000,),
        ).fetchall()
    return {
        symbol: quote
        for ts, symbol, *quote in rows
        if 0 < cutoff * 1000 - ts <= 45000 and 0 < cutoff * 1000 - quote[-1] <= 240000
    }


def closing_books(root, boundary):
    path = root / "depth" / f"{boundary}.json"
    if not path.exists():
        return {}
    return {
        s: b for s, b in json.loads(path.read_text()).items() if 0 < boundary * 1000 - b["received"] <= 30000
    }


def record_hour(state, boundary, quotes, *, books=None):
    costs = state["scenario"]["costs"]
    previous = state["mark"]
    now, realized, change, cash_return = {}, {}, {}, {}
    for s, pos in state["positions"].items():
        qty = pos["qty"]
        if books is not None and qty:
            try:
                px = executable(books[s], -qty, costs)
                now[s] = pos["cash"] + qty * px - abs(qty) * px * costs["commission"] / 10000
            except (KeyError, ValueError, IndexError):
                now[s] = None
        else:
            now[s] = (
                pos["cash"]
                if state.get("rate") and not qty
                else (liquidation(pos, quotes[s], costs) if s in quotes else None)
            )
        realized[s] = pos["realized"]
        if previous and now[s] is not None and previous["nav"].get(s) is not None:
            change[s] = now[s] - previous["nav"][s]
            cash_return[s] = realized[s] - previous["realized"][s]
    state["mark"] = dict(
        time=boundary, nav=now, realized=realized, depth=sorted(books) if books is not None else []
    )
    if not previous:
        return
    valid = previous["time"] == boundary - HOUR and len(change) == len(state["positions"])
    if not valid or state["invalid"]:
        change, cash_return = {}, {}
    counts = state["counts"]
    for s in counts:
        counts[s] = counts[s] + 1 if change.get(s, 0) > 1e-9 else 0
    good = sum(v >= 5 for v in counts.values())
    state["hours"].append(
        dict(
            start=previous["time"],
            end=boundary,
            pnl=change,
            realized=cash_return,
            five=good,
            qualified=good >= 18,
            invalid=state["invalid"] or not valid,
        )
    )
    state["invalid"] = False
    if boundary % 86400 == 0:
        group = state["hours"][-24:]
        if (
            len(group) == 24
            and group[0]["start"] == boundary - 86400
            and not any(h["invalid"] for h in group)
        ):
            amounts = {s: sum(h["pnl"][s] for h in group) for s in counts}
            state["days"].append(
                dict(
                    end=boundary,
                    pnl=sum(amounts.values()),
                    by_symbol=amounts,
                    positive=sum(v > 1e-9 for v in amounts.values()),
                )
            )


def funding_rates(root, start, end):
    with closing(readonly(root / "funding.sqlite3")) as db:
        return db.execute(
            "SELECT symbol,ms,rate,mark FROM payments WHERE ms>=? AND ms<? ORDER BY ms",
            (start * 1000, end * 1000),
        ).fetchall()


def charge(state, rows):
    debits = {}
    for symbol, ms, rate, price in rows:
        if symbol not in state["positions"]:
            continue
        p = state["positions"][symbol]
        if ms <= p["last_payment"]:
            continue
        if p["qty"] and price <= 0:
            raise ValueError("缺少资金费标记价格")
        debit = p["qty"] * rate * price
        p["last_payment"] = ms
        p["cash"] -= debit
        p["realized"] -= debit
        p["funding"] += debit
        debits[symbol] = debit
    return debits


def refresh_hour(root, cutoff, names):
    db = root / "bars-1h.sqlite3"
    os.environ["TRADER_SNAPSHOT_DB"] = str(db)
    with closing(readonly(db)) as con:
        cursors = dict(
            con.execute(
                "SELECT symbol,max(time) FROM bars WHERE source='binance' AND interval='1h' GROUP BY symbol"
            )
        )

    def advance(symbol):
        start = cursors[symbol] + HOUR
        if start < cutoff:
            update("perp", symbol, "1h", start, cutoff)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(advance, names))


def expected_payments(boundary, symbols):
    fields = request("perp", "premiumIndex", {})
    return [
        q["symbol"]
        for q in fields
        if q["symbol"] in symbols and int(q["nextFundingTime"]) // 1000 == boundary
    ]


def refresh_payments(root, names, start, end, expected):
    records = request(
        "perp", "fundingRate", {"startTime": start * 1000, "endTime": end * 1000 - 1, "limit": 1000}
    )
    rows = read_rates(records, names, start * 1000, end * 1000)
    missing = set(expected).difference(r[0] for r in rows)
    if missing:
        raise RuntimeError(f"等待资金费发布 {sorted(missing)}")
    with closing(connect(root)) as db, db:
        db.executemany("INSERT OR REPLACE INTO payments VALUES(?,?,?,?)", rows)
    return rows


def prepare(root, model, boundary, history_start, *, anchor=None):
    names = model["spec"]["symbols"]
    if model["spec"]["kind"] == "rate":
        from .rate_live import forecast

        allocation = forecast(root, model, anchor, boundary)
        return dict(
            allocation=allocation,
            boundary=boundary,
            input_end=boundary - HOUR,
            issued=int(time.time()),
            side={s: 0 for s in names},
            due=expected_payments(boundary, names),
        )
    cutoff = boundary - HOUR
    refresh_hour(root, cutoff, names)
    needs_rates = model["spec"]["kind"] in ("adaptive", "ensemble")
    start = history_start if history_start is not None else cutoff - 2016 * HOUR
    panel = load_panel(root, "1h", start, cutoff, required_funding=needs_rates)
    take_profit = None
    conditional = None
    if "continuation" in model:
        from .continuation import alternatives

        config = model["continuation"]
        both = alternatives(panel, model)
        side = both["base"][-1]
        conditional = dict(rule=config, side=dict(zip(names, both[config["style"]][-1].tolist())))
    elif "overlay" in model:
        from .overlay import decision, indications

        signal, gate = decision(indications(panel, model["spec"]), model["overlay"])
        side = signal[-1]
        if bool(gate[-1, 0]):
            take_profit = model["overlay"]
    else:
        side = targets(panel, model["spec"])[-1]
    allocation = None
    if "sizing" in model:
        from .managed import live_weights

        weights = live_weights(panel, model)
        sizing = model["sizing"]
        allocation = dict(
            weights=dict(zip(names, weights.tolist())),
            threshold=sizing["threshold"],
            due=(boundary // 3600) % sizing["turn"] == 0,
            restore=False,
        )
    return dict(
        allocation=allocation,
        lag=model.get("lag", 0),
        boundary=boundary,
        input_end=cutoff,
        issued=int(time.time()),
        side=dict(zip(names, side.tolist())),
        due=expected_payments(boundary, names),
        take_profit=take_profit,
        conditional=conditional,
    )


def new_account(model, digest, first):
    names = model["spec"]["symbols"]
    return dict(
        model=digest,
        rate=model["spec"].get("kind") == "rate",
        capital=model.get("capital", 10000.0),
        scenario=model["scenario"],
        first=first,
        next=first,
        mark=None,
        positions={
            s: dict(
                qty=0.0, cash=0.0, fees=0.0, funding=0.0, entry=0.0, realized=0.0, fills=0, last_payment=0
            )
            for s in names
        },
        counts={s: 0 for s in names},
        hours=[],
        days=[],
        trades=[],
        forecasts=[],
        pending=None,
        invalid=False,
        charges=[],
        deferred=None,
    )


def arm_limits(state, signal, market, prices):
    state["limits"] = {}
    rule = signal.get("take_profit")
    if not rule:
        return
    for symbol, pos in state["positions"].items():
        qty = pos["qty"]
        if not qty or symbol not in prices or symbol not in market["rules"]:
            continue
        tick = market["rules"][symbol]["tick"]
        direction = 1 if qty > 0 else -1
        anchor = prices[symbol][0]
        if "net_bps" in rule:
            prior = state["mark"]["nav"][symbol]
            if prior is None:
                continue
            goal = state["scenario"]["notional"] * rule["net_bps"] / 10000
            target = (prior + goal - pos["cash"]) / (qty - abs(qty) * rule["maker_bps"] / 10000)
            target = max(target, anchor + tick) if qty > 0 else min(target, anchor - tick)
        else:
            target = anchor * (1 + direction * rule["goal"] / 10000)
        px = (math.ceil if qty > 0 else math.floor)(target / tick) * tick
        state["limits"][symbol] = dict(
            price=px,
            tick=tick,
            first_ms=(signal["boundary"] + 300) * 1000,
            until_ms=(signal["boundary"] + HOUR) * 1000,
            maker_bps=rule["maker_bps"],
        )


def check_limits(state, market):
    changed = False
    stamp = market["asof_ms"]
    for symbol, order in list(state.get("limits", {}).items()):
        if not order["first_ms"] <= stamp < order["until_ms"] or symbol not in market["quotes"]:
            continue
        last, bid, ask, bid_size, ask_size, book_ms = market["quotes"][symbol]
        if book_ms < order["first_ms"] or stamp - book_ms > 30000:
            continue
        pos = state["positions"][symbol]
        qty = pos["qty"]
        px = order["price"]
        if qty > 0:
            through = min(last, bid) >= px + order["tick"] * 0.999 and bid_size >= qty
        else:
            through = max(last, ask) <= px - order["tick"] * 0.999 and ask_size >= -qty
        if not qty or not through:
            continue
        fee = abs(qty) * px * order["maker_bps"] / 10000
        gain = (px - pos["entry"]) * qty - fee
        pos["cash"] += qty * px - fee
        pos["realized"] += gain
        pos["fees"] += fee
        pos["fills"] += 1
        pos["entry"] = pos["qty"] = 0.0
        state["trades"].append(
            dict(
                symbol=symbol,
                ts=stamp,
                quantity=-qty,
                price=px,
                fee=fee,
                target=0,
                realized=gain,
                passive=True,
            )
        )
        del state["limits"][symbol]
        changed = True
    return changed


def apply_condition(state, signal, prices):
    conditional = signal.get("conditional")
    if not conditional:
        return
    previous = state.get("references", {})
    refs = {s: prices[s][0] for s in state["positions"] if s in prices}
    state["references"] = refs
    signal["trim"] = signal["boundary"] % 86400 == 0
    if len(previous) != len(state["positions"]) or len(refs) != len(state["positions"]):
        state["active"] = False
        return
    rule = conditional["rule"]
    moves = [refs[s] / previous[s] - 1 for s in refs]
    broad = max(sum(x > 0 for x in moves), sum(x < 0 for x in moves))
    strong = abs(statistics.median(moves)) >= rule["min_move"]
    profitable = sum(v > 0 for v in state["counts"].values())
    if rule.get("trigger") == "breadth":
        active = (broad >= rule["threshold"] and strong) or (state.get("active", False) and profitable >= 18)
    else:
        active = profitable >= rule["threshold"] and (strong or state.get("active", False))
    allocation = signal.get("allocation")
    if allocation:
        allocation["restore"] = bool(state.get("active") and not active)
    state["active"] = active
    if active:
        signal["side"] = conditional["side"]
        signal["take_profit"] = rule


def record_execution(path, state, signal, symbol, book, rules, stamp, allocation, trim):
    boundary = signal["boundary"]
    if any(
        v["symbol"] == symbol and v["ts"] >= boundary * 1000 and not v.get("passive") for v in state["trades"]
    ):
        return
    signature = book_receipt.save(path.parent, boundary, symbol, stamp, book, rules)
    position = state["positions"][symbol]
    scenario = state["scenario"]
    args = book, rules, scenario["notional"], scenario["costs"], stamp
    if allocation:
        fill = managed_fill(position, symbol, allocation, *args)
    else:
        fill = apply_fill(position, symbol, signal["side"][symbol], *args, trim=trim)
    if fill:
        fill["book_sha256"] = signature
        state["trades"].append(fill)
        atomic_json(path, state)


def settle(root, path, state, signal, market, now):
    boundary = signal["boundary"]
    if state["next"] != boundary or signal["issued"] > boundary or now < boundary:
        raise ValueError("决策与结算时间不一致")
    if state["mark"] is None or state["mark"]["time"] < boundary:
        prices = last_quotes(root, boundary)
        record_hour(state, boundary, prices, books=closing_books(root, boundary))
        apply_condition(state, signal, prices)
        state.setdefault("books_since", boundary)
        if state.get("rate"):
            from .rate_live import set_budget

            set_budget(state, signal, prices)
        else:
            signal["by_weight"] = bool(signal.get("allocation") and not state.get("active"))
        state["deferred"] = dict(
            start=boundary, quantities={s: p["qty"] for s, p in state["positions"].items()}, due=signal["due"]
        )
        state["forecasts"].append(signal)
        atomic_json(path, state)
    scenario = state["scenario"]
    allocation = signal.get("allocation") if not state.get("active") else None
    scheduled = boundary + signal.get("lag", 0)
    if scheduled <= now <= scheduled + 120:
        trim = {
            s
            for s, p in state["positions"].items()
            if signal.get("trim")
            and s in market["quotes"]
            and abs(p["qty"]) * market["quotes"][s][0] > 1.2 * scenario["notional"]
        }
        orders = [
            s
            for s, p in state["positions"].items()
            if (signal["side"][s] != 0 and p["qty"] * signal["side"][s] <= 0)
            or (signal["side"][s] == 0 and p["qty"] != 0)
            or s in trim
        ]

        if allocation:
            done = {t["symbol"] for t in state["trades"] if t["ts"] >= boundary * 1000}
            rebalance = allocation["due"] or allocation["restore"]
            orders = [
                s
                for s, p in state["positions"].items()
                if rebalance and s not in done and (allocation["weights"][s] or p["qty"])
            ]

        def orderbook(s):
            try:
                return s, request("perp", "depth", dict(symbol=s, limit=100 if state.get("rate") else 20))
            except Exception:
                LOG.exception("深度查询失败 %s", s)
                return s, None

        with ThreadPoolExecutor(max_workers=3) as workers:
            for s, book in workers.map(orderbook, orders):
                if not book:
                    state["invalid"] = True
                    continue
                stamp = time.time_ns() // 1000000
                if stamp // 1000 > scheduled + 120 or not -2000 <= stamp - int(book["E"]) <= 30000:
                    state["invalid"] = True
                    continue
                try:
                    record_execution(
                        path, state, signal, s, book, market["rules"][s], stamp, allocation, s in trim
                    )
                except (KeyError, ValueError, IndexError) as exc:
                    LOG.warning("跳过模拟成交 %s %s", s, exc)
                    state["invalid"] = True
                    continue
    else:
        state["invalid"] = True
    arm_limits(state, signal, market, last_quotes(root, boundary + signal.get("lag", 0)))
    state["next"] += HOUR
    state["pending"] = None
    atomic_json(path, state)
    LOG.info(
        "账户 %s 结算至 %s，累计成交 %d 笔，已结算 %d 小时",
        path.parent.name,
        utc(boundary),
        len(state["trades"]),
        len(state["hours"]),
    )


def settle_payment(root, state, now):
    event = state["deferred"]
    start = event["start"]
    if now < start + 70:
        return
    rows = refresh_payments(root, state["positions"], start, start + 60, event["due"])
    previous = {s: p["qty"] for s, p in state["positions"].items()}
    try:
        for s, p in state["positions"].items():
            p["qty"] = event["quantities"][s]
        amounts = charge(state, rows)
    finally:
        for s, p in state["positions"].items():
            p["qty"] = previous[s]
    state["charges"].append(dict(time=start, amounts=amounts))
    if state["forecasts"] and state["forecasts"][-1]["boundary"] == start:
        signal = state["forecasts"][-1]
        if "net_bps" in (signal.get("take_profit") or {}):
            arm_limits(
                state,
                signal,
                json.loads((root / "quotes.json").read_text()),
                last_quotes(root, start + signal.get("lag", 0)),
            )
    state["deferred"] = None


def advance(root, path, model, state, now, history_start):
    if state["deferred"]:
        settle_payment(root, state, now)
        if state["deferred"] is None:
            atomic_json(path, state)
        return
    boundary = state["next"]
    if now >= boundary:
        if now < boundary + model.get("lag", 0):
            return
        if state["pending"] is None:
            state["pending"] = dict(boundary=boundary, issued=now, side={}, due=[])
            state["invalid"] = True
            record_hour(state, boundary, last_quotes(root, boundary), books=closing_books(root, boundary))
            state["deferred"] = dict(
                start=boundary, quantities={s: p["qty"] for s, p in state["positions"].items()}, due=[]
            )
            state["next"] += HOUR
            state["pending"] = None
            state["invalid"] = True
            atomic_json(path, state)
            return
        settle(root, path, state, state["pending"], json.loads((root / "quotes.json").read_text()), now)
        return
    if state.get("limits"):
        market = json.loads((root / "quotes.json").read_text())
        if 0 <= now * 1000 + 1000 - market["asof_ms"] < 30000 and check_limits(state, market):
            atomic_json(path, state)
    lead = model.get("lead_sec", 1500 if "continuation" in model else 2400 if "overlay" in model else 3300)
    if state["pending"] is None and now >= boundary - lead:
        state["pending"] = prepare(root, model, boundary, history_start, anchor=state["first"])
        atomic_json(path, state)
        LOG.info("已冻结 %s 的决策，使用截至 %s 的完整数据", utc(boundary), utc(boundary - HOUR))


def account_loop(root, model_path, history_start):
    raw = model_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    model = json.loads(raw)
    path = model_path.parent / "paper.json"
    if not path.exists():
        first = (int(time.time()) // HOUR + 1) * HOUR
        atomic_json(path, new_account(model, digest, first))
    while True:
        try:
            state = json.loads(path.read_text())
            if state["model"] != digest:
                raise ValueError("模型版本与账户不一致")
            now = int(time.time())
            advance(root, path, model, state, now, history_start)
            until = state["next"] - time.time()
            time.sleep(max(0.2, min(4 if state.get("limits") else 10, until)))
        except Exception:
            LOG.exception("账户 %s 暂停推进，保留存档", path.parent.name)
            time.sleep(15)


def accounts(root, groups):
    jobs = []
    seen = set()
    for name, origin in groups:
        if not name or name in (".", "..") or Path(name).name != name or name in seen:
            raise ValueError("账户名称无效或重复")
        seen.add(name)
        folder = root / name
        model_path = folder / "model.json"
        data = model_path.read_bytes()
        state = json.loads((folder / "paper.json").read_text())
        if (
            hashlib.sha256(data).hexdigest() != state["model"]
            or set(json.loads(data)["spec"]["symbols"]) != state["positions"].keys()
        ):
            raise ValueError(f"{name} 模型与账本不一致")
        jobs.append((model_path, timestamp(origin) if origin != "auto" else None))
    return jobs


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path)
    group.add_argument("--account", nargs=2, action="append", metavar=("NAME", "HISTORY_START"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--history-start", type=timestamp)
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(threadName)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.model:
        if args.check:
            cli.error("请用 --account 核对已有账本")
        account_loop(args.state, args.model, args.history_start)
        return
    jobs = accounts(args.state, args.account)
    LOG.info("已核对账户 %s", [p.parent.name for p, _ in jobs])
    if args.check:
        return
    with ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="sim") as workers:
        handles = [workers.submit(account_loop, args.state, model, origin) for model, origin in jobs]
        for handle in handles:
            handle.result()


if __name__ == "__main__":
    main()
