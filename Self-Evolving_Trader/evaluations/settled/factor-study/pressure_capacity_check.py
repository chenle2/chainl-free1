from pathlib import Path
import sys
from functools import lru_cache
import time
import math
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from sim.rate_fit import month_edges
from sim.rate_audit import estimate, write_csv
from sim.regime_observation import digest
from sim.basket import utc
from sim.group_ledger import frozen, read
from matched_fills import Shortfall, Bounded, LIMIT
from sim.scheduled_exit import scheduled_exit
from sim.volume_allocation import match_volume
from sim.depth_cost import execution_cost
from paired_engine import history, config, planned
from pressure_audit import HOME, CASES, tab
from pressure_impact import measure, CHOICES, signal, CACHED, DIR as OUT, RATES, verify


class Scheduled(Bounded):
    def __init__(self, lag, costs, quotes, share):
        self.share = share
        super().__init__(lag, costs)
        self.steps = {}
        self.closing = []
        self.quotes = quotes

    def assign(self, t, view, index, budget, held, goal):
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        return super().assign(t, view, index, budget, held, goal)

    def __call__(self, t, sym, delta, base, volume, estimate_cost, active):
        if not active or t % 3600 != 3599:
            return super().__call__(t, sym, delta, base, volume, estimate_cost, active)
        table = self.quotes(utc(t)[:7]).markets[sym]
        position = scheduled_exit(table, delta, float(self.steps[sym]), int(t), 42, self.share)
        if position.remaining != 0:
            raise Shortfall(f"预定平仓用量不足 {utc(t)} {sym} {position.remaining} {delta} {position.filled}")
        price = position.notional / abs(position.filled)
        assert price > 0 and math.isfinite(price) and t - 42 * 60 < position.last_second <= t
        cost = execution_cost(delta, base, price, volume, self.costs["slippage"], self.costs["commission"])
        self.closing.append(
            (utc(t), sym, delta, price, position.last_second - (t - 42 * 60), position.notional, cost)
        )
        self.tally["close"] += 1
        self.records.append([utc(t), sym, delta, base, "close", utc(position.last_second), price, cost])
        return cost


class Windowed(Scheduled):
    def assign(self, t, view, index, budget, held, goal):
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        series = self.quotes(utc(t)[:7])
        duration = min(LIMIT["entry"], (self.ends[utc(t)[:7]] - int(t) - 42 * 60 - self.lag) // 60)
        assert 1 <= duration <= LIMIT["entry"]
        fraction = self.share
        names = view.panel.symbols
        shape = len(names), duration
        opening = np.ones(shape)
        qty = np.zeros((*shape, 2))
        amount = np.zeros_like(qty)
        prior = np.where(view.live[index], held, 0.0)
        assert (abs(goal[~view.live[index]]) < 1e-10).all()
        for j, coin in enumerate(names):
            if prior[j] == goal[j] == 0:
                continue
            item = series.markets[coin]
            first = (int(t) + self.lag - item.opening) // 60
            if first < 0 or first + duration > len(item.bars):
                raise Shortfall(f"{utc(t)} {coin} 缺分钟报价")
            cut = slice(first, first + duration)
            opening[j] = item.bars[cut, 0]
            qty[j] = item.quantity[cut]
            amount[j] = item.value[cut]
        fills, mean, offset, path, blocked = match_volume(
            prior,
            goal,
            view.step,
            view.minimum,
            view.min_amount,
            float(budget),
            0.25,
            fraction,
            opening,
            qty,
            amount,
        )
        fills = np.where(abs(fills - prior) < view.step * 1e-7, prior, fills)
        self.pending = {}
        for j in np.flatnonzero(abs(goal - prior) > view.step * 1.0e-7):
            requested = goal[j] - prior[j]
            turnover = fills[j] - prior[j]
            assert requested * turnover >= -1e-9 and abs(turnover) <= abs(requested) + 1.0e-6
            self.tally["requested"] += 1
            if abs(goal[j] - fills[j]) > 1e-6 * view.step[j]:
                reason = "部分" if offset[j] >= 0 else "未成交"
                self.tally[reason] += 1
                self.messages.append(
                    [
                        utc(t),
                        names[j],
                        prior[j],
                        goal[j],
                        fills[j],
                        turnover,
                        view.panel.open[index, j],
                        reason,
                        int(blocked[j]),
                    ]
                )
            if offset[j] >= 0:
                assert abs(path[j].sum() * view.step[j] - turnover) < 1e-6
                self.pending[names[j]] = mean[j], int(t) + self.lag + 60 * (int(offset[j]) + 1) - 1
        return fills


@lru_cache(maxsize=30)
def volume_limits(quote, begin, length, symbols, steps, delay, fraction):
    archive = quote(utc(begin)[:7])
    estimates = []
    for name, step in zip(symbols, steps):
        row = archive.markets[name]
        assert row.opening == begin
        size = np.zeros((length, 60, 2))
        n = len(row.quantity) // 60
        size[:n] = row.quantity.reshape(n, 60, 2)
        sample = size[length - 337 : length - 2, delay // 60 : delay // 60 + 15]
        lots = np.floor(sample * fraction / step + 1.0e-9) * step
        capacity = lots.sum(1)
        windows = np.lib.stride_tricks.sliding_window_view(capacity, 168, axis=0)
        assert windows.shape == (168, 2, 168)
        estimates.append(np.percentile(windows, 25.0, axis=2))
    return np.stack(estimates, 1)


def trace_schedule(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, mode):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        assert (lo, hi) == (begin, end)
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        assert len(scheduled_weights) == len(p.time) - before and decisions.shape == p.close.shape
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        history = volume_limits(
            reprice.quotes,
            begin,
            len(p.time) - before,
            p.symbols,
            tuple(view.step),
            reprice.lag,
            reprice.share,
        )
        selected = np.zeros(len(p.symbols), dtype=bool)
        for k, ts in enumerate(p.time[before:]):
            i = before + k
            op, close = p.open[i], p.close[i]
            tick = increments[i]
            cutoff = i - 1 - model["lag_hours"]
            volume = view.volume[cutoff]
            funding = held * p.funding[i]
            prior = held * (op - previous) + reserve - funding
            available = max(0.0, capital)
            limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
            valid = view.live[i]
            q = held.copy()
            amounts = held * previous
            gross = np.sum(abs(amounts))
            scheduled = bool(scheduled_weights[k])
            if scheduled or gross > available:
                w = decisions[cutoff] if scheduled else amounts / gross
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            rest = len(p.time) - i
            if rest <= 168:
                prev = history[168 - rest]
                cap = prev[np.arange(len(view.step)), (held < 0).astype(int)]
                entry = prev[np.arange(len(view.step)), (q < 0).astype(int)]
                selected |= (abs(held) > cap * rest / 2.0) | (abs(q) > entry * rest / 2.0)
                required = selected | (rest <= 6)
                pace = np.where(selected, 2, 1)
                units = np.rint(abs(held) / view.step).astype(np.int64)
                leave = np.maximum(units - (units * pace + rest - 1) // rest, 0) * view.step
                decrease = np.minimum(leave, abs(q))
                valid_quantity = (held * q > 0.0) & (decrease >= view.minimum)
                q[required] = np.where(valid_quantity, np.sign(held) * decrease, 0.0)[required]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            trade = (q - held) * op
            fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
            reserve = estimate(abs(q) * close, close, volume, tick, cost)
            if reprice is not None:
                for j in np.flatnonzero(abs(trade) > 1.0e-7):
                    fee[j] = reprice(
                        int(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(volume[j]),
                        float(fee[j]),
                        bool(valid[j]),
                    )
                if i + 1 == len(p.time):
                    for j in np.flatnonzero(q):
                        reserve[j] = reprice(
                            int(hi - 1),
                            p.symbols[j],
                            float(-q[j]),
                            float(close[j]),
                            float(volume[j]),
                            float(reserve[j]),
                            True,
                        )
            net = prior + q * (close - op) - fee - reserve
            capital += net.sum()
            if capital <= 0:
                raise Shortfall(f"可平仓净值耗尽 {utc(ts)}")
            assert not reprice.pending
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                trades.append(
                    [
                        utc(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(fee[j]),
                        float(volume[j]),
                        float(tick[j]),
                    ]
                )
            for s, v in zip(p.symbols, net):
                contributions[s] = contributions.get(s, 0.0) + float(v)
            rows.append(
                [
                    utc(ts),
                    float(net.sum()),
                    float(capital),
                    float(abs(q) @ close),
                    float(fee.sum()),
                    float(funding.sum()),
                    float(reserve.sum()),
                ]
            )
            held = q
            previous = close
        for j in np.flatnonzero(abs(held) > 0):
            trades.append(
                [
                    utc(hi - 1),
                    p.symbols[j],
                    float(-held[j]),
                    float(previous[j]),
                    float(reserve[j]),
                    float(volume[j]),
                    float(tick[j]),
                ]
            )
    return rows, trades, contributions


MARKETS = {}
VALUES = {}
DEST = HOME / "liquid-validation"


def inputs():
    verify()
    records = read(OUT / "evidence.json")
    assert digest(OUT / "annual.csv") == records["tables"]["annual.csv"]
    df = tab(OUT / "annual.csv")
    keep = df[(df.连续 == 1) & (df.策略.isin([0, 41])) & (df.退出 == 19) & (df.仓位上限 == 10000)]
    for r in keep.itertuples():
        VALUES[r.策略, r.参与率, r.复投, r.费用, r.起点, r.延迟, r.年, r.递补] = (
            r.起始权益,
            r.结束权益,
            r.成交数,
            r.成交支出,
            r.编号,
        )
    assert len(VALUES) == 2880
    for key in CASES:
        signal(key)
        MARKETS[key] = history(*key, "pressure", ("regime-half",))


def job(task):
    y, o, p, fraction, strategy, lag = task
    src, signals, _ = CACHED[y, o]
    source = MARKETS[y, o]
    active = np.ones(len(src.clock), dtype=bool)
    plans = planned(source.months, p, signals[[0, 1, 20, 35, 41, 45, 47, 50, 56].index(strategy)], active)
    output = []
    for cost in ("压力", "常规", "高成本"):
        for mode in (0, 1):
            base, total, count, bill, idx = VALUES[strategy, fraction, mode, cost, p, lag, y, o]
            assert tuple(CHOICES[idx]) == (strategy, fraction, 19)
            model = dict(
                config("regime-half", "pressure"),
                reinvest=bool(mode),
                threshold=0.005 if strategy == 0 else 0.02,
            )
            commission, slip = RATES[cost]
            model["scenario"]["costs"].update(commission=commission, slippage=slip)
            tape = Windowed(lag, model["scenario"]["costs"], source.quotes, fraction)
            tape.ends = {utc(a)[:7]: b for a, b, *_ in plans}
            current = base
            hourly = []
            paid = []
            for a, b, v, weights, flag in plans:
                ledger, orders, _ = trace_schedule(v, model, a, b, weights, flag, tape, p, current, 19)
                current = ledger[-1][2]
                hourly.extend(r[1] for r in ledger)
                paid.extend(r[4] for r in orders)
            _, ref = measure(idx, cost, p, lag, mode, 10000, base, (y, o))
            order_error = abs(math.fsum(paid) - bill)
            hour_error = float(abs(np.asarray(hourly) - ref).max())
            assert (
                hour_error < 1.0e-6
                and order_error < 1.0e-6
                and abs(total - current) < 1.0e-5
                and len(paid) == count
            )
            output.append([*task, cost, mode, len(hourly), int(count), hour_error, order_error])
    source.quotes.cache_clear()
    volume_limits.cache_clear()
    return output


def main(n):
    start = time.time()
    inputs()
    jobs = [
        (y, o, p, fraction, k, lag)
        for y, o in CASES
        for k in (0, 41)
        for p in range(6)
        for fraction in (0.005, 0.01, 0.025, 0.05)
        for lag in (180, 600)
    ]
    totals = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(job, k) for k in jobs]):
            totals.extend(f.result())
            if len(totals) % 120 == 0:
                print(len(totals), time.time() - start, flush=True)
    assert len(totals) == 2880
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / "comparison.csv"
    write_csv(
        path,
        "年 递补 起点 参与率 策略 延迟 费用 复投 小时 成交数 每小时误差 成本误差".split(),
        sorted(totals),
    )
    frozen(
        DEST / "verified.json",
        dict(
            program=digest(Path(__file__)),
            control=digest(OUT / "evidence.json"),
            table=digest(path),
            rows=len(totals),
            elapsed=time.time() - start,
        ),
    )
    print(
        "独立复核",
        len(totals),
        sum(v[8] for v in totals),
        max(v[-2] for v in totals),
        max(v[-1] for v in totals),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
