from pathlib import Path
import sys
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
from matched_fills import Shortfall
from reserved_factors import Windowed
from paired_engine import history, config, planned
from pressure_audit import HOME, tab, CASES
from pressure_conflict import LIMIT, signal, measure, DIR as OUT, CACHED
from pressure_exit import TIMING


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
        historical = (
            np.quantile(
                np.lib.stride_tricks.sliding_window_view(p.volume * p.close, 24, axis=0), 0.10, axis=2
            )
            * 0.01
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
            window = TIMING[mode]
            safe = historical[cutoff - 23]
            if window > 0 and rest <= window:
                selected |= (
                    (np.maximum(abs(q), abs(held)) * previous > safe)
                    if mode == 8
                    else np.ones(len(q), dtype=bool)
                )
                units = np.rint(abs(held) / view.step).astype(np.int64)
                to_sell = (units + rest - 1) // rest
                allowed = (units - to_sell) * view.step
                allowed = np.where(allowed >= view.minimum, allowed, 0.0)
                clipped = np.sign(held) * np.minimum(abs(q), allowed)
                clipped[held * q <= 0.0] = 0.0
                q[selected] = clipped[selected]
            if mode in (10, 11) or (mode == 9 and rest <= 24):
                restricted = abs(q) * previous > safe
                lots = np.floor(safe / (view.step * previous) + 1.0e-9) * view.step
                lots[lots < view.minimum] = 0.0
                q[restricted] = (np.sign(q) * lots)[restricted]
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
SELECTED = [0, 1, 9, 10, 3, 33, 34, 45, 5, 57, 58, 59]
TABLE = {}
DIRECTORY = HOME / "signal-validation"


def populate():
    facts = read(OUT / "evidence.json")
    assert all(digest(OUT / f) == v for f, v in facts["tables"].items())
    assert facts["code"] == digest(Path(__file__).with_name("pressure_conflict.py"))
    df = tab(OUT / "annual.csv")
    targets = df[df.编号.isin(SELECTED) & (df.费用 == "压力")]
    for r in targets.itertuples():
        TABLE[r.编号, r.复投, r.连续, r.起点, r.延迟, r.年, r.递补] = (
            r.起始权益,
            r.净收益,
            int(r.成交数),
            r.成交支出,
        )
    for key in CASES:
        signal(key)
        MARKETS[key] = history(*key, "pressure", ("regime-half",))


def chunk(job):
    idx, p, year, o, mode = job
    prices, cohort, _ = CACHED[year, o]
    source = MARKETS[year, o]
    schedule = planned(source.months, p, cohort[idx], np.ones(len(prices.clock), dtype=bool))
    model = dict(config("regime-half", "pressure"), reinvest=bool(mode), threshold=LIMIT[idx])
    results = []
    for continuous in (0, 1):
        for lag in (180, 600):
            funds, gain, orders, cost = TABLE[idx, mode, continuous, p, lag, year, o]
            tape = Windowed(lag, model["scenario"]["costs"], source.quotes)
            tape.ends = {utc(a)[:7]: b for a, b, *_ in schedule}
            balance = funds
            hourly = []
            paid = []
            for a, b, v, w, active in schedule:
                ledger, trades, _ = trace_schedule(v, model, a, b, w, active, tape, p, balance, 7)
                hourly.extend(row[1] for row in ledger)
                balance = ledger[-1][2]
                paid.extend(e[4] for e in trades)
            _, ref = measure(idx, "压力", p, lag, mode, 10000, funds, (year, o))
            diff = float(abs(ref - np.asarray(hourly)).max())
            assert diff < 1.0e-6 and abs(balance - funds - gain) < 1.0e-5
            error = abs(math.fsum(paid) - cost)
            assert len(paid) == len(tape.records) == orders and error < 1.0e-6
            results.append([idx, p, year, o, mode, continuous, lag, len(hourly), orders, diff, error])
    source.quotes.cache_clear()
    return results


def main(n):
    start = time.time()
    populate()
    jobs = [(i, p, y, o, mode) for i in SELECTED for y, o in CASES for p in range(6) for mode in (0, 1)]
    result = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(chunk, j) for j in jobs]):
            result.extend(f.result())
            if len(result) % 96 == 0:
                print(len(result), time.time() - start, flush=True)
    assert len(result) == 2880
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    report = DIRECTORY / "verified.csv"
    write_csv(
        report, "编号 起点 年 递补 复投 连续 延迟 小时 成交数 逐时偏差 交易成本误差".split(), sorted(result)
    )
    frozen(
        DIRECTORY / "report.json",
        dict(
            proof=digest(OUT / "evidence.json"),
            script=digest(Path(__file__)),
            file=digest(report),
            records=len(result),
            elapsed=time.time() - start,
        ),
    )
    print(
        "已复核",
        len(result),
        sum(r[7] for r in result),
        max(r[9] for r in result),
        max(r[10] for r in result),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
