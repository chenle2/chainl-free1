from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, timestamp, utc, positive_streaks
from .signals import changes, ema


@dataclass(frozen=True)
class Plan:
    entry_bps: int
    target_bps: int
    stop_bps: int
    maker_bps: float
    taker_bps: float
    slippage_bps: float
    spread_bps: float
    notional: float


@dataclass
class PathResult:
    net: np.ndarray
    fired: np.ndarray
    fees: np.ndarray
    start: np.ndarray


def forecast(panel, horizon):
    close = np.log(panel.close)
    diff = changes(close, horizon)
    trend = ema(close, 6) - ema(close, 24)
    median = np.median(diff, axis=1, keepdims=True)
    flow = 2 * panel.buy - panel.volume
    signals = dict(
        momentum=diff,
        broad=median + 0.0 * diff,
        trend=trend,
        residual=diff - median,
        flow=flow,
        breakout=close - ema(close, 72),
        fixed=np.ones_like(diff),
    )
    signals["active"] = np.where(abs(diff) > np.sqrt(horizon) * 0.01, diff, 0.0)
    return {k: np.sign(v).astype(np.int8) for k, v in signals.items()}


def side_path(bars, anchor, plan, direction):
    slots = 3600 // bars.seconds
    if slots % 12 or len(bars.time) != len(anchor) * slots:
        raise ValueError("需要对齐的完整小时，使用 1m 或 5m 行情")
    size = anchor.shape
    first = slots // 12
    last = slots - first
    expiry = slots * 2 // 3
    tick = bars.ticks[None, :]
    shape = (len(anchor), slots, len(bars.symbols))
    op, hi, lo, vol = [x.reshape(shape) for x in (bars.open, bars.high, bars.low, bars.volume)]

    def price(px):
        return (np.floor if direction > 0 else np.ceil)(px / tick) * tick

    if plan.entry_bps:
        entry = price(anchor * (1 - direction * plan.entry_bps / 10000))
        rests = direction * (op[:, first, :] - entry) > 0
    else:
        open_px = op[:, first, :]
        entry = open_px + direction * (
            np.maximum(tick, open_px * plan.spread_bps / 10000) / 2 + open_px * plan.slippage_bps / 10000
        )
        rests = np.ones(size, dtype=bool)
    rests &= vol[:, :first, :].sum(axis=1) * anchor >= plan.notional * 5
    tp = -price(-entry * (1 + direction * plan.target_bps / 10000))
    stop = price(entry * (1 - direction * plan.stop_bps / 10000))
    units = plan.notional / entry
    start = np.full(size, slots, dtype=np.int16)
    exit_px = np.zeros(size)
    status = np.zeros(size, dtype=np.uint8)
    prev = np.zeros(size, dtype=bool)
    for k in range(first, last):
        opening = op[:, k, :]
        adverse = (lo if direction > 0 else hi)[:, k, :]
        favorable = (hi if direction > 0 else lo)[:, k, :]
        enough = vol[:, k, :] > 0
        through = direction * (entry - adverse) >= tick * 0.999 if plan.entry_bps else (k == first)
        if k < expiry:
            fresh = (start == slots) & rests & through & (enough if plan.entry_bps else True)
            start[fresh] = k
        holding = (start <= k) & (status == 0)
        stop_hit = holding & (direction * (adverse - stop) <= 0)
        tp_hit = holding & prev & (direction * (favorable - tp) >= tick * 0.999) & enough
        stop_hit &= ~(tp_hit & (direction * (opening - tp) >= tick * 0.999))
        tp_hit &= ~stop_hit
        status[stop_hit] = 1
        status[tp_hit] = 2
        exit_px[stop_hit] = (np.minimum if direction > 0 else np.maximum)(opening, stop)[stop_hit]
        exit_px[tp_hit] = tp[tp_hit]
        prev = holding
    filled = start != slots
    timeout = filled & (status == 0)
    exit_px[timeout] = op[:, last, :][timeout]
    market = filled & (status != 2)
    penalty = np.maximum(tick, exit_px * plan.spread_bps / 10000) / 2 + exit_px * plan.slippage_bps / 10000
    exit_px -= direction * penalty * market
    fee_entry = plan.maker_bps if plan.entry_bps else plan.taker_bps
    fees = (
        units * (entry * fee_entry + exit_px * np.where(market, plan.taker_bps, plan.maker_bps)) / 10000 * filled
    )
    net = np.where(filled, direction * (exit_px - entry) * units - fees, 0.0)
    return PathResult(net, filled, fees, start)


def choose(long, short, decisions):
    def select(field):
        return np.where(decisions > 0, field(long), np.where(decisions < 0, field(short), 0))

    return select(lambda x: x.net), select(lambda x: x.fired), select(lambda x: x.fees)


def summarize(net, fired, fees, plan, first):
    days = net.reshape(-1, 24, net.shape[1]).sum(axis=1)
    capital = plan.notional * net.shape[1]
    values = net.sum(axis=1) / capital
    curve = np.r_[0.0, np.cumsum(values)]
    daily = days.sum(axis=1) / capital
    runs, qualified = positive_streaks(net, 5)
    best = qualified.argmax()
    draws = np.maximum.accumulate(curve) - curve
    positive_days = (daily > 1.0e-10).mean()
    score = (
        daily.mean() / (daily.std() + 0.0002)
        + positive_days
        - draws.max()
        + 0.025 * qualified.max()
        + 0.06 * qualified.mean()
    )
    return dict(
        score=float(score),
        net_pct=float(100 * curve[-1]),
        profitable_symbols=int((net.sum(axis=0) > 1.0e-9).sum()),
        drawdown_pct=float(100 * draws.max()),
        positive_days=int((daily > 1.0e-10).sum()),
        days=len(days),
        best_five_hours=int(qualified.max()),
        best_start=utc(first + 3600 * (int(best) - 4)) if qualified.max() else None,
        five_hour_hits=int((qualified >= 18).sum()),
        hours=len(net),
        individual_five=int((runs.max(0) >= 5).sum()),
        win_rate=float((net > 1e-9).sum() / max(1, fired.sum())),
        fill_count=int(fired.sum()),
        fees=float(fees.sum()),
        gross_pct=float(100 * (net.sum() + fees.sum()) / capital),
    )


def grid():
    for entry, goal, stop in product((0, 10, 25, 50, 100), (10, 20, 40, 80), (40, 100, 200)):
        if entry == 0 and goal <= 10:
            continue
        yield Plan(entry, goal, stop, 2.0, 5.0, 1.0, 4.0, 500.0)


def study(state, start, end, interval, locked):
    past = load_panel(state, "1h", start - 400 * 3600, end, required_funding=False)
    intraday = load_panel(state, interval, start, end, required_funding=False)
    anchor = past.close[399:-1]
    if not np.isclose(intraday.open[:: 3600 // intraday.seconds], past.open[400:], rtol=0.00001).all():
        raise ValueError("周期起点价格不匹配")
    signals = {k: v[399:-1] for k, v in forecast(past, 3).items()}
    scenarios = [Plan(**locked["plan"])] if locked else grid()
    results = []
    for plan in scenarios:
        long = side_path(intraday, anchor, plan, 1)
        short = side_path(intraday, anchor, plan, -1)
        for key, side in signals.items():
            for direction in (-1, 1):
                if locked and (key != locked["signal"] or direction != locked["direction"]):
                    continue
                net, fired, fees = choose(long, short, side * direction)
                result = summarize(net, fired, fees, plan, start)
                row = dict(plan=asdict(plan), signal=key, direction=direction, **result)
                if locked:
                    row["hourly"] = net.tolist()
                results.append(row)
    return sorted(results, key=lambda x: -x["score"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--interval", choices=["1m", "5m"], default="5m")
    cli.add_argument("--locked", type=Path)
    args = cli.parse_args()
    locked = json.loads(args.locked.read_text())["winner"] if args.locked else None
    if locked and timestamp(json.loads(args.locked.read_text())["end"]) > args.start:
        raise ValueError("样本时间重叠")
    scores = study(args.state, args.start, args.end, args.interval, locked)
    print(
        len(scores),
        "positive",
        sum(s["net_pct"] > 0 for s in scores),
        "best five",
        max(s["best_five_hours"] for s in scores),
    )
    print({k: v for k, v in scores[0].items() if k != "hourly"})
    atomic_json(
        args.output,
        dict(
            start=utc(args.start),
            end=utc(args.end),
            interval=args.interval,
            winner=scores[0],
            runners_up=scores[1:],
        ),
    )


if __name__ == "__main__":
    main()
