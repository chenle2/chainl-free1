from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from microstructure.transactions import read_trades
from microstructure.depth_archive import book_file
from microstructure.watch import atomic_json
from .basket import scenario_for, timestamp, utc
from .continuation import research
from .engine import ExecutionCosts
from .minute_audit import quotes
from .rolling_policy import inputs


def taker(ms, prices, sizes, maker, delta, start, fee, spread, slip, tick):
    arrival = start + 60000
    first, stop = ms.searchsorted([arrival, arrival + 30000])
    if first == stop:
        return None
    side = 1 if delta > 0 else -1
    selected = np.flatnonzero(maker[first:stop] == (delta < 0)) + first
    need = abs(delta)
    volume = 0.0
    for j in selected:
        n = min(need, sizes[j])
        volume += n * prices[j]
        need -= n
        if need < 1e-10:
            vwap = volume / abs(delta)
            ref = prices[first]
            impact = max((vwap - ref) * side, spread * ref / 2, tick / 2) + slip * ref
            rounded = (math.ceil if side == 1 else math.floor)((ref + side * impact) / tick) * tick
            return dict(
                ms=int(ms[j]),
                reference=float(ref),
                vwap=float(vwap),
                price=float(rounded),
                quantity=float(delta),
                fee=float(rounded * abs(delta) * fee),
            )
    return None


def passive(ms, prices, sizes, maker, qty, price, threshold, tick, fee):
    if not qty:
        return None
    cross = prices >= price + tick * 0.999 if qty > 0 else prices <= price - tick * 0.999
    valid = np.flatnonzero(cross & (ms >= threshold) & (maker == (qty < 0)))
    if not valid.size:
        return None
    sufficient = np.cumsum(sizes[valid]).searchsorted(abs(qty))
    if sufficient == len(valid):
        return None
    j = valid[sufficient]
    return dict(
        ms=int(ms[j]),
        price=float(price),
        quantity=float(-qty),
        fee=float(abs(qty) * price * fee),
        through=float(prices[j]),
    )


def depth_price(levels, delta, slip, tick, commission):
    if not levels:
        return None
    side = "buy" if delta > 0 else "sell"
    level = next((r for r in levels[side] if r["qty"] >= abs(delta)), None)
    if level is None:
        return None
    # 同侧按成交优先级排序，前若干档的均价不会差于对应价格区间的全量均价。
    adverse = level["price"] * (1 + slip if delta > 0 else 1 - slip)
    price = (math.ceil if delta > 0 else math.floor)(adverse / tick) * tick
    return dict(
        ms=levels["time"] * 1000,
        quantity=float(delta),
        price=price,
        fee=abs(float(delta)) * price * commission,
        vwap=level["price"],
        depth=level["qty"],
        band=level["percent"],
    )


def verify(
    root, start, stop, checkpoint, sample, rule, scenario, use_depth, *, post_only=False, opening_slot="open"
):
    panel, choices, _, _, (steps, minimum, min_amount) = sample
    notional = scenario.notional
    costs = scenario.costs
    commission = costs.commission / 10000
    spread = costs.spread / 10000
    slip = costs.slippage / 10000
    maker_rate = rule["maker_bps"] / 10000
    goal = rule["net_bps"] * notional / 10000
    names = panel.symbols
    previous = checkpoint["previous"].copy()
    previous_nav = previous * checkpoint["previous_close"] - checkpoint["reserve"]
    active = checkpoint["active"]
    depth = {}
    unavailable = []
    if use_depth:
        for j, symbol in enumerate(names):
            depth[symbol] = json.loads(book_file(root, start, symbol).read_text())["points"]
            if not previous[j]:
                continue
            book = depth[symbol][str(start)].get("mark")
            close = depth_price(book, -previous[j], slip, panel.ticks[j], commission)
            if close:
                previous_nav[j] = previous[j] * close["price"] - close["fee"]
            else:
                unavailable.append([start, symbol])
    opening = previous_nav.copy()
    balance = np.zeros_like(previous)
    tape = [read_trades(root, start, s) for s in names]
    records = []
    earnings = []
    for stamp in range(start, stop, 3600):
        i = panel.time.searchsorted(stamp)
        signal = choices[rule["style"] if active else "base"][i]
        nav = np.empty_like(balance)
        trades = []
        for j, s in enumerate(names):
            ms_all = tape[j][0]
            a, b = ms_all.searchsorted([stamp * 1000, (stamp + 3600) * 1000])
            ms, px, size, maker = (values[a:b] for values in tape[j])
            if not len(ms) or not math.isclose(px[-1], panel.close[i, j], rel_tol=1e-7):
                raise ValueError(f"{s} {utc(stamp)} 收盘价与逐笔行情不一致")
            tick = panel.ticks[j]
            target = signal[j]
            qty = previous[j]
            funding = float(qty * panel.funding[i, j])
            balance[j] -= funding
            delay = {"early": 0, "middle": 30, "open": 60, "late": 180}[opening_slot]
            index = int(ms.searchsorted((stamp + delay) * 1000))
            if index == len(ms):
                raise ValueError(f"{s} 缺少成交")
            reference = px[index]
            book = depth[s][str(stamp)].get(opening_slot) if use_depth else None
            if book and book["buy"] and book["sell"]:
                reference = (book["buy"][0]["price"] + book["sell"][0]["price"]) / 2
            resize = stamp % 86400 == 0 and abs(qty) * reference > 1.2 * notional
            next_qty = target * math.floor(notional / reference / steps[j]) * steps[j]
            if abs(next_qty) < minimum[j] or abs(next_qty) * reference < min_amount[j]:
                next_qty = 0.0
            entry = exit_trade = None
            missed = False
            if (qty * target <= 0 or resize) and abs(next_qty - qty) > 1.0e-10:
                if use_depth:
                    entry = depth_price(book, next_qty - qty, slip, tick, commission)
                else:
                    entry = taker(
                        ms, px, size, maker, next_qty - qty, stamp * 1000, commission, spread, slip, tick
                    )
                if entry:
                    balance[j] -= entry["fee"] + entry["price"] * entry["quantity"]
                    qty = next_qty
                else:
                    missed = True
            if active and qty and not missed:
                line = (previous_nav[j] + goal - balance[j]) / (qty - abs(qty) * maker_rate)
                limit = (
                    max(math.ceil(line / tick) * tick, reference + tick)
                    if qty > 0
                    else min(math.floor(line / tick) * tick, reference - tick)
                )
                if post_only:
                    if not book or not book["buy"] or not book["sell"]:
                        unavailable.append([stamp, s])
                        limit = None
                    elif qty > 0:
                        limit = max(limit, (math.ceil(book["buy"][0]["price"] / tick) + 1) * tick)
                    else:
                        limit = min(limit, (math.floor(book["sell"][0]["price"] / tick) - 1) * tick)
                if limit is not None and limit > 0:
                    exit_trade = passive(ms, px, size, maker, qty, limit, (stamp + 300) * 1000, tick, maker_rate)
                if exit_trade:
                    balance[j] -= exit_trade["fee"] + exit_trade["price"] * exit_trade["quantity"]
                    qty = 0.0
            mark = qty * px[-1] - abs(qty) * (max(px[-1] * spread, tick) / 2 + px[-1] * (slip + commission))
            if use_depth and qty:
                later = depth[s][str(stamp + 3600)].get("mark")
                close = depth_price(later, -qty, slip, tick, commission)
                if close:
                    mark = qty * close["price"] - close["fee"]
                else:
                    unavailable.append([stamp + 3600, s])
            nav[j] = balance[j] + mark
            trades.append(
                dict(
                    symbol=s,
                    begin_qty=float(previous[j]),
                    end_qty=float(qty),
                    entry=entry,
                    exit=exit_trade,
                    missed=missed,
                    mark=float(mark),
                    funding=funding,
                    net=float(nav[j] - previous_nav[j]),
                )
            )
            previous[j] = qty
        pnl = nav - previous_nav
        previous_nav = nav
        earnings.append(pnl)
        records.append(dict(time=utc(stamp), active=active, transactions=trades))
        close, op = panel.close[i], panel.open[i]
        winners = int((pnl > 1e-9).sum())
        broad = max((close > op).sum(), (close < op).sum())
        move = abs(float(np.median(close / op - 1))) >= rule["min_move"]
        if rule.get("trigger") == "breadth":
            active = bool((broad >= rule["threshold"] and move) or (active and winners >= 18))
        else:
            active = bool(winners >= rule["threshold"] and (move or active))
    data = np.array(earnings)
    np.testing.assert_allclose(data.sum(axis=0), previous_nav - opening, atol=1.0e-8)
    qualified = [s for s, v in zip(names, (data > 1.0e-9).all(0)) if v]
    missed = [t["symbol"] for h in records for t in h["transactions"] if t["missed"]]
    return dict(
        start=utc(start),
        end=utc(stop),
        symbols=names,
        qualified=qualified,
        complete=len(qualified) >= 18 and not missed and not unavailable,
        missing_depth=unavailable,
        net=float(data.sum()),
        missing=missed,
        hourly=data.tolist(),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--starts", type=timestamp, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", action="store_true")
    args = parser.parse_args()
    folds = json.loads(args.folds.read_text())
    results = {}
    for method in args.methods:
        panel, options, _, _, lot = inputs(args.state, folds, method)
        if not results:
            upper, lower, delayed = quotes(args.state, panel)
        sample = panel, options, upper, lower, lot
        cfg = json.loads((args.state / f"rolling-{method}.json").read_text())["winner"]["rule"]
        scenario = scenario_for(panel, 500.0, ExecutionCosts(10, 3, 5))
        checkpoints = dict.fromkeys(args.starts)
        summary, _ = research(sample, scenario, [cfg], execution_open=delayed, checkpoints=checkpoints)
        results[method] = dict(rule=cfg, summary=summary[0], windows=[])
        for start in args.starts:
            result = verify(
                args.state, start, start + 5 * 3600, checkpoints[start], sample, cfg, scenario, args.depth
            )
            results[method]["windows"].append(result)
            print(
                method,
                utc(start),
                len(result["qualified"]),
                round(result["net"], 4),
                result["missing"],
                result["missing_depth"],
                flush=True,
            )
            atomic_json(args.output, results)


if __name__ == "__main__":
    main()
