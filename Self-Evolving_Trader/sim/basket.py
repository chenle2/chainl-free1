from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import numpy as np

from microstructure.history import PERIODS
from .engine import ExecutionCosts


def utc(stamp):
    return datetime.fromtimestamp(int(stamp), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp(day):
    value = datetime.fromisoformat(day.replace("Z", "+00:00"))
    return int((value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp())


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=12)


@dataclass(frozen=True)
class Panel:
    symbols: tuple[str, ...]
    time: np.ndarray
    seconds: int
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    buy: np.ndarray
    funding: np.ndarray
    ticks: np.ndarray

    def cut(self, start, end):
        a, b = self.time.searchsorted([start, end])
        return Panel(
            self.symbols,
            self.time[a:b],
            self.seconds,
            self.open[a:b],
            self.high[a:b],
            self.low[a:b],
            self.close[a:b],
            self.volume[a:b],
            self.buy[a:b],
            self.funding[a:b],
            self.ticks[a:b] if self.ticks.ndim == 2 else self.ticks,
        )


def load_panel(root, interval, start, end, *, required_funding=True, universe=None, rules=None):
    spec = json.loads((root / "quotes.json").read_text())
    names = tuple(spec["fixed"]["perp"] if universe is None else universe)
    period = PERIODS[interval]
    if len(set(names)) != len(names) or not names or start >= end or start % period or end % period:
        raise ValueError("固定样本或时间范围无效")
    stamps = np.arange(start, end, period, dtype=np.int64)
    size = (len(stamps), len(names))
    fields = [np.empty(size) for _ in range(6)]
    funding = np.zeros(size)
    contracts = spec["rules"] if rules is None else rules
    ticks = np.array([contracts[s]["tick"] for s in names])
    with closing(readonly(root / f"bars-{interval}.sqlite3")) as db:
        for j, symbol in enumerate(names):
            rows = db.execute(
                """SELECT time,open,high,low,close,tick_volume,taker_buy_volume,available_ms
                FROM bars WHERE source='binance' AND symbol=? AND interval=? AND time>=? AND time<? ORDER BY time""",
                (symbol, interval, int(start), int(end)),
            )
            for i in range(0, len(stamps), 4096):
                count = min(4096, len(stamps) - i)
                chunk = np.asarray(rows.fetchmany(count), dtype=float)
                expected = stamps[i : i + count]
                if len(chunk) != count or not np.array_equal(chunk[:, 0], expected):
                    actual = chunk[:, 0] if len(chunk) else []
                    missing = np.setdiff1d(expected, actual)
                    raise ValueError(f"{symbol} {interval} 覆盖不完整，首个缺口 {utc(missing[0])}")
                if not np.isfinite(chunk).all() or (chunk[:, 7] > (expected + period) * 1000).any():
                    raise ValueError(f"{symbol} {interval} 行情缺失或延迟")
                for k, out in enumerate(fields, 1):
                    out[i : i + count, j] = chunk[:, k]
    if required_funding:
        with closing(readonly(root / "funding.sqlite3")) as db:
            for j, symbol in enumerate(names):
                rows = db.execute(
                    "SELECT ms,rate,mark FROM payments WHERE symbol=? AND ms>=? AND ms<? ORDER BY ms",
                    (symbol, int(start) * 1000, int(end) * 1000),
                ).fetchall()
                points = [start] + [ms // 1000 for ms, _, _ in rows] + [end]
                if max(np.diff(points)) > 8 * 3600 + 60:
                    raise ValueError(f"{symbol} 资金费率存在缺口")
                for ms, rate, mark in rows:
                    idx = (ms // 1000 - int(start)) // period
                    funding[idx, j] += rate * (mark or fields[0][idx, j])
    return Panel(names, stamps, period, *fields, funding, ticks)


@dataclass(frozen=True)
class Scenario:
    notional: float
    costs: ExecutionCosts
    full_spread_bps: tuple[float, ...]

    def __post_init__(self):
        if not np.isfinite(self.notional) or self.notional <= 0:
            raise ValueError("名义本金无效")
        if any(not np.isfinite(x) or x < 0 for x in self.full_spread_bps):
            raise ValueError("点差无效")


def scenario_for(panel, notional, costs):
    return Scenario(notional, costs, (costs.spread,) * len(panel.symbols))


def rates(panel, scenario):
    c = scenario.costs
    floor = np.array(scenario.full_spread_bps) / 10000
    friction = (c.slippage + c.commission) / 10000
    return (
        friction + 0.5 * np.maximum(panel.ticks / panel.open, floor),
        friction + 0.5 * np.maximum(panel.ticks / panel.close, floor),
    )


@dataclass
class Ledger:
    change: np.ndarray
    fills: np.ndarray
    turnover: np.ndarray
    fees: np.ndarray
    funding: np.ndarray
    positions: np.ndarray


def replay(panel, targets, scenario, latency, execution_rates):
    if targets.shape != panel.close.shape or not np.isin(targets, [-1, 0, 1]).all() or latency < 1:
        raise ValueError("目标仓位、延迟或行情形状无效")
    delay = 1 + latency
    side = np.zeros(targets.shape, dtype=np.int8)
    side[delay:] = targets[:-delay]
    flip = side != np.vstack((np.zeros_like(side[:1]), side[:-1]))
    opened = np.maximum.accumulate(np.where(flip, np.arange(len(side))[:, None], 0), axis=0)
    units = side * scenario.notional / np.take_along_axis(panel.open, opened, axis=0)
    return marked_ledger(panel, units, flip, execution_rates)


def marked_ledger(panel, units, flip, execution_rates):
    prior = np.vstack((np.zeros_like(units[:1]), units[:-1]))
    last = np.vstack((panel.open[:1], panel.close[:-1]))
    turnover = abs(units - prior) * panel.open
    traded = turnover * execution_rates[0]
    liquidation = abs(units) * panel.close * execution_rates[1]
    adjustment = liquidation - np.vstack((np.zeros_like(liquidation[:1]), liquidation[:-1]))
    carry = prior * panel.funding
    movement = prior * (panel.open - last) + units * (panel.close - panel.open)
    net = movement - traded - adjustment - carry
    return Ledger(net, flip, turnover, traded + adjustment, carry, units)


def blocks(values, stamps, block_sec, bar_sec):
    if block_sec % bar_sec or len(values) != len(stamps):
        raise ValueError("统计周期不匹配")
    n = block_sec // bar_sec
    offset = int((-stamps[0] % block_sec) // bar_sec)
    length = max(0, (len(values) - offset) // n)
    data = (
        values[offset : offset + length * n].reshape(length, n, -1)
        if length
        else np.empty((0, n, values.shape[1]))
    )
    return stamps[offset : offset + length * n : n], data.sum(axis=1)


def positive_streaks(hourly, length):
    if length < 1:
        raise ValueError("连续时长须为正")
    wins = (np.asarray(hourly) > 1e-9) & np.isfinite(hourly)
    count = np.zeros_like(wins, dtype=np.int32)
    if len(wins):
        indices = np.arange(1, len(wins) + 1)[:, None]
        count = indices - np.maximum.accumulate(np.where(wins, 0, indices), axis=0)
    return count, (count >= length).sum(axis=1)


def metrics(panel, ledger, scenario, start, end):
    sl = slice(*panel.time.searchsorted([start, end]))
    net = ledger.change[sl]
    stamps = panel.time[sl]
    if len(net) == 0:
        raise ValueError("区间没有交易数据")
    times, hourly = blocks(net, stamps, 3600, panel.seconds)
    _, daily = blocks(net, stamps, 86400, panel.seconds)
    run, success = positive_streaks(hourly, 5)
    daily_run, _ = positive_streaks(daily, 1)
    curve = np.r_[0.0, net.sum(axis=1).cumsum()]
    max_dd = (np.maximum.accumulate(curve) - curve).max()
    capital = scenario.notional * len(panel.symbols)
    valid = success[4:]
    best = int(valid.argmax()) + 4 if len(valid) else None
    peak = run.max(axis=0) if len(run) else np.zeros(len(panel.symbols))
    return dict(
        first_utc=utc(stamps[0]),
        end_utc=utc(stamps[-1] + panel.seconds),
        symbols=len(panel.symbols),
        hours=len(hourly),
        days=len(daily),
        pnl=float(net.sum()),
        net_pct=float(100 * net.sum() / capital),
        drawdown_pct=float(100 * max_dd / capital),
        costs=float(ledger.fees[sl].sum()),
        funding=float(ledger.funding[sl].sum()),
        fills=int(ledger.fills[sl].sum()),
        turnover=float(ledger.turnover[sl].sum()),
        profitable_symbols=int((net.sum(axis=0) > 1e-9).sum()),
        best_five_hours=int(valid.max(initial=0)),
        five_hour_windows=len(valid),
        best_start=utc(times[best - 4]) if best is not None else None,
        five_hour_hits=int((valid >= 18).sum()),
        individual_five=int((peak >= 5).sum()),
        daily_positive=int((daily.sum(axis=1) > 1e-9).sum()),
        daily_eighteen=int(((daily > 1e-9).sum(axis=1) >= 18).sum()),
        longest_daily_run=int(positive_streaks(daily.sum(axis=1, keepdims=True), 1)[0].max(initial=0)),
        per_symbol={
            s: dict(
                pnl=float(net[:, i].sum()),
                positive_hours=int((hourly[:, i] > 1e-9).sum()),
                max_hours=int(peak[i]),
                winning_days=int((daily[:, i] > 1e-9).sum()),
                max_days=int(daily_run[:, i].max(initial=0)),
            )
            for i, s in enumerate(panel.symbols)
        },
        scenario=asdict(scenario),
    )
