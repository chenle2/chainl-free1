from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, scenario_for, rates, utc, timestamp, positive_streaks
from .engine import ExecutionCosts
from .exposure import lots
from .harvest import forecasts, shift
from .signals import targets


def attainable_prices(bars, panel, notional):
    n = 3600 // bars.seconds
    slot = 300 // bars.seconds
    dims = len(panel.time), n, len(panel.symbols)
    traded = bars.volume.reshape(dims)[:, slot:] * panel.open[:, None, :] >= notional * 5
    upper = np.where(traded, bars.high.reshape(dims)[:, slot:], 0.0).max(axis=1)
    lower = np.where(traded, bars.low.reshape(dims)[:, slot:], np.inf).min(axis=1)
    return upper, lower


def alternatives(panel, model):
    base = targets(panel, model["spec"])
    other, _ = forecasts(panel, delay=0)
    consensus = np.sign(base.sum(axis=1, keepdims=True))
    return {
        "base": base,
        "consensus": np.broadcast_to(consensus, base.shape),
        "follow": other["common6"],
        "fade": -other["common6"],
        "short": -np.ones_like(base),
        "long": np.ones_like(base),
    }


def momentum_rules():
    for style, threshold, goal, motion in product(
        ["follow", "fade", "base", "short", "long", "consensus"],
        [15, 18],
        [2, 5, 10],
        [0.008, 0.012, 0.016, 0.02, 0.025, 0.035],
    ):
        yield dict(
            style=style, threshold=threshold, net_bps=goal, min_move=motion, maker_bps=2.0, trigger="breadth"
        )


def rules():
    for style, threshold, profit, volatility in product(
        ["base", "consensus", "follow", "fade", "short", "long"],
        [16, 18],
        [2, 5, 10, 18],
        [0.0, 0.004, 0.008, 0.016],
    ):
        yield dict(style=style, threshold=threshold, net_bps=profit, min_move=volatility, maker_bps=2.0)


def candidates(state, model, start, end, interval):
    full = load_panel(state, "1h", timestamp("2025-11-15"), end)
    i = full.time.searchsorted(start)
    choices = {k: shift(v, 2)[i:] for k, v in alternatives(full, model).items()}
    panel = full.cut(start, end)
    bars = load_panel(state, interval, start, end, required_funding=False)
    hi, lo = attainable_prices(bars, panel, model["scenario"]["notional"])
    meta = json.loads((state / "quotes.json").read_text())
    return panel, choices, hi, lo, lots(panel.symbols, meta["rules"])


def research(inputs, scenarios, trial, *, execution_open=None, checkpoints=None, allocation=None, triggers=None):
    panel, choices, hi, lo, (step, minimum, min_amount) = inputs
    nominal = scenarios.notional
    m, n = len(trial), len(panel.symbols)
    size = (m, n)
    cap = nominal * n
    goal = np.array([a["net_bps"] for a in trial])[:, None] * nominal / 10000
    threshold = np.array([a["threshold"] for a in trial])
    rate = np.array([a["maker_bps"] for a in trial])[:, None] / 10000
    move = np.array([a["min_move"] for a in trial])
    market_trigger = np.array([r.get("trigger") == "breadth" for r in trial])
    previous, reserve, profit, cost, funding, daily = [np.zeros(size) for _ in range(6)]
    counts = np.zeros(size, dtype=int)
    active = np.zeros(m, dtype=bool)
    previous_active = active.copy()
    activations, positive, peak_dd, peak, best, hits, orders, full_days = [np.zeros(m) for _ in range(8)]
    fee_open, fee_close = rates(panel, scenarios)
    all_sides = np.stack(list(choices.values()), axis=1)
    mode = np.array([list(choices).index(a["style"]) for a in trial])
    sessions = []
    win_days = []
    distinct = np.zeros(m, dtype=int)
    last_qualified = np.full(m, -100)
    seen = np.zeros(m, dtype=bool)
    record = []
    previous_close = panel.open[0]
    for i, stamp in enumerate(panel.time):
        if checkpoints is not None and int(stamp) in checkpoints:
            if m != 1:
                raise ValueError("核对成交时只允许一个账户")
            checkpoints[int(stamp)] = dict(
                previous=previous[0].copy(),
                reserve=reserve[0].copy(),
                previous_close=previous_close.copy(),
                active=bool(active[0]),
            )
        o = panel.open[i] if execution_open is None else execution_open[i]
        c = panel.close[i]
        if triggers is not None:
            active = active | triggers[i]
        has_side = np.where(active[:, None], all_sides[i, mode], choices["base"][i])
        target = np.floor(nominal / o / step) * step * has_side
        target = np.where((abs(target) >= minimum) & (abs(target) * o >= min_amount), target, 0.0)
        same = previous * has_side > 0
        if stamp % 86400 == 0:
            same &= abs(previous) * o <= 1.2 * nominal
        qty = np.where(same, previous, target)
        if allocation is not None:
            weights, cfg = allocation
            weight = weights[i]
            desired = np.sign(weight) * np.floor(abs(weight) * nominal / o / step) * step
            desired = np.where((abs(desired) >= minimum) & (abs(desired) * o >= min_amount), desired, 0.0)
            delta = desired - previous
            resize = (
                (abs(delta) * o >= cfg["threshold"] * nominal)
                | (desired * previous < 0)
                | (abs(previous) * o > 1.2 * nominal)
            )
            allowed = (abs(delta) >= minimum) & ((abs(delta) * o >= min_amount) | (desired == 0.0))
            due = (stamp // 3600) % cfg["turn"] == 0
            restore = previous_active[:, None] & ~active[:, None]
            regular = np.where(allowed & ((due & resize) | restore), desired, previous)
            qty = np.where(active[:, None], qty, regular)
        previous_active = active
        changed = abs(qty - previous) > 1e-10
        exchange = abs(qty - previous) * o * fee_open[i]
        payment = previous * panel.funding[i]
        starting = previous * (o - previous_close) + reserve - exchange - payment
        hit = np.zeros(size, dtype=bool)
        price = np.broadcast_to(c, size)
        if active.any():
            safe_qty = np.where(qty == 0.0, 1.0, qty)
            break_even = (goal - starting + safe_qty * o) / (safe_qty - abs(safe_qty) * rate)
            tick = panel.ticks
            above = np.maximum(np.ceil(break_even / tick) * tick, o + tick)
            below = np.minimum(np.floor(break_even / tick) * tick, o - tick)
            hit = active[:, None] & (
                ((qty > 0) & (hi[i] >= above + tick * 0.999)) | ((qty < 0) & (lo[i] <= below - tick * 0.999))
            )
            price = np.where(hit, np.where(qty > 0, above, below), c)
        remaining = np.where(hit, 0.0, qty)
        next_reserve = abs(remaining) * c * fee_close[i]
        passive = hit * abs(qty) * price * rate
        change = starting + qty * (price - o) - passive - next_reserve
        profit += change
        daily += change
        orders += changed.sum(axis=1) + hit.sum(axis=1)
        cost += exchange + passive
        funding += payment
        reserve = next_reserve
        previous = remaining
        previous_close = c
        total = profit.sum(axis=1)
        peak = np.maximum(peak, total)
        peak_dd = np.maximum(peak_dd, peak - total)
        counts = np.where(change > 1e-9, counts + 1, 0)
        passed = (counts >= 5).sum(axis=1)
        best = np.maximum(best, passed)
        hits += passed >= 18
        seen |= passed >= 18
        new_hit = (passed >= 18) & (i - last_qualified >= 5)
        distinct += new_hit
        last_qualified[new_hit] = i
        activations += active
        if m == 1:
            record.append(change[0].tolist())
        if (stamp + 3600) % 86400 == 0:
            positive += daily.sum(axis=1) > 1e-9
            full_days += (daily > 1e-9).sum(axis=1) >= 18
            sessions.append(daily.sum(axis=1).copy())
            win_days.append(seen.copy())
            seen.fill(False)
            daily.fill(0.0)
        if triggers is not None:
            active = active & ((counts > 0).sum(axis=1) >= 18)
            continue
        high_vol = abs(np.median(c / panel.open[i] - 1)) >= move
        broad = max((c > panel.open[i]).sum(), (c < panel.open[i]).sum())
        profitable = (counts > 0).sum(axis=1)
        active = np.where(
            market_trigger,
            ((broad >= threshold) & high_vol) | (active & (profitable >= 18)),
            (profitable >= threshold) & (high_vol | active),
        )
    by_day = np.asarray(sessions) / cap
    month = panel.time[::24].astype("datetime64[s]").astype("datetime64[M]").astype(int)
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(month))]
    monthly = np.add.reduceat(by_day, starts)
    event_days = np.array(win_days, dtype=int)
    event_months = np.add.reduceat(event_days, starts)
    stressed = (profit - 0.5 * (cost + reserve)).sum(axis=1) / cap
    worst = np.minimum.reduce([row.sum(axis=0) for row in np.array_split(by_day, 3)])
    breadth = (profit > 1.0e-9).sum(axis=1)
    rating = (
        by_day.mean(axis=0) / (by_day.std(axis=0) + 1.0e-5)
        + stressed
        + worst
        - peak_dd / cap
        + positive / len(sessions)
        + breadth / n
        + best * 0.035
        + np.log1p(hits) * 0.2
    )
    values = []
    for j, rule in enumerate(trial):
        values.append(
            dict(
                rule=rule,
                score=float(rating[j]),
                net_pct=float(total[j] / cap * 100),
                stressed_pct=float(100 * stressed[j]),
                worst_third_pct=float(worst[j] * 100),
                drawdown_pct=float(peak_dd[j] / cap * 100),
                eligible_coins=int(breadth[j]),
                daily_positive=int(positive[j]),
                daily_eighteen=int(full_days[j]),
                days=len(sessions),
                best_five_hours=int(best[j]),
                five_hour_hits=int(hits[j]),
                separate_hits=int(distinct[j]),
                hit_days=int(event_days[:, j].sum()),
                hit_months=int((event_months[:, j] > 0).sum()),
                positive_months=int((monthly[:, j] > 0).sum()),
                months_pct=(monthly[:, j] * 100).tolist(),
                ex_best_pct=float((total[j] - profit[j].max()) / cap * 100),
                trades=int(orders[j]),
                active_hours=int(activations[j]),
                funding=float(funding[j].sum()),
                costs=float((cost[j] + reserve[j]).sum()),
            )
        )
    return sorted(values, key=lambda r: -r["score"]), record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--interval", choices=["1m", "5m"], default="5m")
    cli.add_argument("--stress", action="store_true")
    cli.add_argument("--locked", action="store_true")
    cli.add_argument("--market-trigger", action="store_true")
    args = cli.parse_args()
    model = json.loads(args.base.read_text())
    if args.locked and args.start < timestamp(model["fit_end"]):
        cli.error("训练与验证区间重叠")
    if not args.locked and args.end != timestamp(model["fit_end"]):
        cli.error("训练截止日期不一致")
    inputs = candidates(args.state, model, args.start, args.end, args.interval)
    cost = ExecutionCosts(10, 3, 5) if args.stress else ExecutionCosts(**model["scenario"]["costs"])
    scenarios = scenario_for(inputs[0], model["scenario"]["notional"], cost)
    trials = (
        [model["continuation"]] if args.locked else list(momentum_rules() if args.market_trigger else rules())
    )
    scores, series = research(inputs, scenarios, trials)
    good = [
        r
        for r in scores
        if r["worst_third_pct"] > 0
        and r["stressed_pct"] > 0
        and r["drawdown_pct"] < 20
        and r["eligible_coins"] >= 12
    ]
    winner = (good or scores)[0]
    print(len(scores), len(good), sum(r["five_hour_hits"] > 0 for r in good), winner, flush=True)
    if args.locked:
        counts, peak = positive_streaks(np.array(series), 5)
        assert int(peak.max()) == winner["best_five_hours"]
        best = max(4, int(peak.argmax()))
        result = dict(
            winner,
            first_utc=utc(args.start),
            end_utc=utc(args.end),
            symbols=inputs[0].symbols,
            best_start=utc(args.start + 3600 * (best - 4)),
            hourly=series,
            individual_five=int((counts.max(0) >= 5).sum()),
        )
        atomic_json(args.output, result)
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        model.update(continuation=winner["rule"], continuation_fit=winner)
        atomic_json(args.output / "model.json", model)
        atomic_json(args.output / "candidates.json", scores)


if __name__ == "__main__":
    main()
