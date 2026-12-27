from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path

from numba import njit
import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .engine import ExecutionCosts
from .net_rate import factors, market, signals


@njit(cache=True)
def friction(amount, price, tick, liquidity, spread, slip, commission):
    if amount == 0.0:
        return 0.0
    impact = slip * (1 + math.sqrt(amount / max(1.0, liquidity * 0.001)))
    return amount * ((commission + impact) / 10000 + 0.5 * max(tick / price, spread / 10000))


@njit(cache=True)
def account(
    prices,
    closing,
    volumes,
    carry,
    ticks,
    steps,
    minimum,
    notionals,
    valid,
    weights,
    first,
    stride,
    capital,
    budget_limit,
    spread,
    slip,
    commission,
    lag,
    turn_floor,
    participation,
    coin_limit,
    exit_rule,
    log,
):
    n, m = closing.shape
    stop_loss, trailing, cooldown, delay, exit_cost = exit_rule
    tracked = np.zeros(m)
    entered = np.zeros(m, dtype=np.int64)
    paused = np.zeros(m, dtype=np.int64)
    stops = 0
    quantities = np.zeros(m)
    proposed = np.zeros(m)
    pnl = np.zeros(n - first)
    cash = capital
    nav = capital
    peak = nav
    dd = 0.0
    fees = 0.0
    funding = 0.0
    trades = 0
    peak_gross = 0.0
    turnover = 0.0
    gross_sum = 0.0
    for t in range(first, n):
        idx = t - first
        # 本期资金费发布前已经定仓，净值取上一期结算值。
        available = max(0.0, nav)
        gross = 0.0
        exit_assets = False
        for j in range(m):
            qty = quantities[j]
            if not qty:
                continue
            charge = qty * carry[t, j]
            cash -= charge
            funding += charge
            gross += abs(qty) * closing[t - 1, j]
            if not valid[t, j]:
                exit_assets = True
            observed = t - 1 - delay
            if stop_loss <= 0 or observed < entered[j]:
                continue
            mark = closing[observed, j]
            if trailing:
                tracked[j] = max(mark, tracked[j]) if qty > 0 else min(mark, tracked[j])
            direction = 1.0 if qty > 0 else -1.0
            if direction * (mark - tracked[j]) <= -tracked[j] * stop_loss:
                paused[j] = t + cooldown
                exit_assets = True
                stops += 1
        budget = 0.98 * min(available, budget_limit)
        scheduled = idx % stride == 0
        resize = scheduled or gross > available
        if resize or exit_assets:
            exposure = 0.0
            for j in range(m):
                previous = quantities[j] * closing[t - 1, j]
                if not valid[t, j] or paused[j] > t:
                    proposed[j] = 0.0
                    continue
                if not resize:
                    proposed[j] = previous
                    continue
                weight = weights[t - 1 - lag, j] if scheduled else previous / gross
                cap = min(volumes[t - 1 - lag, j] * participation, budget * coin_limit)
                target = min(cap, max(-cap, weight * budget))
                if previous * target > 0 and abs(target - previous) < turn_floor * budget:
                    target = previous
                proposed[j] = target
                exposure += abs(target)
            scale = min(1.0, budget / max(1.0e-9, exposure))
            current_gross = 0.0
            for j in range(m):
                price = prices[t, j]
                target = proposed[j] * scale
                q = math.copysign(math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j], target)
                if abs(q) < minimum[j] or abs(q) * price < notionals[j]:
                    q = 0.0
                keep = scale >= 1.0 - 1.0e-12 and proposed[j] == quantities[j] * closing[t - 1, j]
                safe = abs(quantities[j]) * price <= abs(target) * (1 + min(turn_floor, 0.01))
                if valid[t, j] and paused[j] <= t and (not resize or (keep and safe)):
                    q = quantities[j]
                held = quantities[j]
                delta = abs(q - held)
                increasing = q * held >= 0.0 and abs(q) > abs(held)
                if delta < minimum[j] - 1e-6 * steps[j] or (increasing and delta * price < notionals[j]):
                    q = held
                amount = abs(q - held) * price
                if amount > 1.0e-7:
                    cost = friction(
                        amount, price, ticks[t, j], volumes[t - 1 - lag, j], spread, slip, commission
                    )
                    if not valid[t, j]:
                        cost += amount * 0.002
                    if paused[j] > t:
                        cost += amount * exit_cost / 10000
                    if q * held <= 0.0:
                        tracked[j] = price
                        entered[j] = t
                    cash -= (q - quantities[j]) * price + cost
                    fees += cost
                    trades += 1
                    turnover += amount
                    quantities[j] = q
                current_gross += abs(quantities[j]) * price
            if current_gross > 0.0 and available > 0.0:
                peak_gross = max(peak_gross, current_gross / available)
        if log.shape[0]:
            log[idx, 0] = cash
            log[idx, 1] = available
            log[idx, 2:] = quantities
        end_nav = cash
        gross = 0.0
        reserve = 0.0
        for j in range(m):
            if quantities[j] == 0.0:
                continue
            price = closing[t, j]
            amount = abs(quantities[j]) * price
            gross += amount
            end_nav += quantities[j] * price
            reserve += friction(amount, price, ticks[t, j], volumes[t - 1 - lag, j], spread, slip, commission)
        gross_sum += gross
        end_nav -= reserve
        if end_nav <= 0.0:
            pnl[idx] = -nav
            return pnl, 1.0, fees, funding, trades, turnover, peak_gross, gross_sum, stops
        pnl[idx] = end_nav - nav
        nav = end_nav
        peak = max(peak, nav)
        dd = max(dd, 1 - nav / peak)
    return pnl, dd, fees + reserve, funding, trades, turnover, peak_gross, gross_sum, stops


def grid(n):
    pairs = [("both", k) for k in (2, 4, 6, 10) if k * 2 <= n]
    single = [(name, k) for name in ("long", "short") for k in (4, 8, n)]
    return pairs + single


def simulate(view, weights, first, stride, capital, limit, cost, lag, turn_floor):
    return budgeted(view, weights, first, stride, capital, limit, cost, lag, turn_floor, 0.0025, 0.25)


def budgeted(view, weights, first, stride, capital, limit, cost, lag, turn_floor, participation, coin_limit):
    return exits(
        view,
        weights,
        first,
        stride,
        capital,
        limit,
        cost,
        lag,
        turn_floor,
        participation,
        coin_limit,
        (0.0, False, 1, lag, 0.0),
    )[:8]


def exits(view, weights, first, stride, capital, limit, cost, lag, turn_floor, participation, coin_limit, rule):
    return run_orders(
        view,
        weights,
        first,
        stride,
        capital,
        limit,
        cost,
        lag,
        turn_floor,
        participation,
        coin_limit,
        rule,
        np.empty((0, 0)),
    )


def inventory(view, weights, first, stride, capital, limit, cost, lag, turn_floor, participation, coin_limit):
    log = np.zeros((len(view.panel.time) - first, len(view.panel.symbols) + 2))
    result = run_orders(
        view,
        weights,
        first,
        stride,
        capital,
        limit,
        cost,
        lag,
        turn_floor,
        participation,
        coin_limit,
        (0.0, False, 1, lag, 0.0),
        log,
    )
    return result[:8], log


def run_orders(
    view, weights, first, stride, capital, limit, cost, lag, turn_floor, participation, coin_limit, rule, log
):
    if rule[0] < 0 or rule[2] < 1 or rule[3] < 0 or rule[4] < 0:
        raise ValueError("风险退出参数无效")
    p = view.panel
    return account(
        p.open,
        p.close,
        view.volume,
        p.funding,
        np.broadcast_to(p.ticks, p.open.shape),
        view.step,
        view.minimum,
        view.min_amount,
        view.live,
        weights,
        first,
        stride,
        capital,
        limit,
        cost.spread,
        cost.slippage,
        cost.commission,
        lag,
        turn_floor,
        participation,
        coin_limit,
        rule,
        log,
    )


def scan(view, first, capital, costs, lag):
    f = factors(view.panel)
    names = []
    results = []
    for factor, span in f:
        for direction in (1, -1):
            for mode, k in grid(len(view.panel.symbols)):
                spec = dict(factor=factor, lookback=span, direction=direction, mode=mode, k=k)
                target = signals(f, spec)
                for stride in (1, 6, 12, 24, 48, 72, 168):
                    net, dd, paid, carry, trades, turn, peak, gross = simulate(
                        view, target, first, stride, capital, capital, costs, lag, 0.005
                    )
                    names.append(dict(spec, stride=stride))
                    results.append(
                        (net.sum(), dd, paid, carry, trades, turn, peak, gross / (len(net) * capital))
                    )
    return names, np.asarray(results)


def sample(root, universe, first, stop):
    if universe == "fixed":
        view = market(root, first - 40 * 86400, stop)
    else:
        from .liquid_panel import liquid_market

        view = liquid_market(root, first, stop, int(universe))
    return view, 40 * 24


def month_edges(start, end):
    from .walk_forward import months

    edges = months(start, end)
    return [(int(a), int(b)) for a, b in zip(edges, edges[1:])]


def rank(months, values, hours, capital):
    matrix = np.stack(values)
    training = int(np.sum(np.array(months) < timestamp("2026-06-01")))
    duration = np.array(hours)
    speed = matrix[:, :, 0] / duration[:, None]
    net = matrix[:, :, 0].sum(axis=0) / duration.sum()
    stressed = (matrix[:, :, 0] - 0.5 * matrix[:, :, 2]).sum(axis=0) / duration.sum()
    early = matrix[:training, :, 0].sum(axis=0) / duration[:training].sum()
    recent = matrix[training:, :, 0].sum(axis=0) / duration[training:].sum()
    positive = (speed > 0).sum(axis=0)
    minus_best = (matrix[:, :, 0].sum(axis=0) - matrix[:, :, 0].max(axis=0)) / duration.sum()
    worst = matrix[:, :, 1].max(axis=0)
    drawdown = np.maximum.accumulate(np.vstack([np.zeros(len(net)), matrix[:, :, 0].cumsum(0)]), axis=0)[
        1:
    ] - matrix[:, :, 0].cumsum(0)
    eligible = (
        (early > 0)
        & (recent > 0)
        & (stressed > 0)
        & (minus_best > 0)
        & (positive >= 5)
        & (worst < 0.45)
        & (drawdown.max(0) < capital * 0.45)
    )
    rate = 0.5 * net + 0.25 * stressed + 0.25 * np.minimum(early, recent)
    score = np.where(eligible, rate, -np.inf)
    return dict(
        speed=net,
        stress=stressed,
        early=early,
        recent=recent,
        positive=positive,
        ex_best=minus_best,
        dd=worst,
        score=score,
        eligible=eligible,
    )


def select(names, criteria):
    order = np.argsort(-criteria["score"], kind="stable")
    leaders = []
    for i in order:
        if not criteria["eligible"][i]:
            break
        cfg = names[i]
        if any(r["rule"]["factor"] == cfg["factor"] for r in leaders):
            continue
        row = dict(rule=cfg, **{key: float(v[i]) for key, v in criteria.items() if key != "eligible"})
        leaders.append(row)
        if len(leaders) >= 12:
            break
    return leaders


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--universe", choices=["fixed", "20", "30"], default="fixed")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, default="2026-01-01")
    cli.add_argument("--cutoff", type=timestamp, default="2026-10-01")
    cli.add_argument("--capital", type=float, default=10000.0)
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    outcomes = []
    dates = []
    hours = []
    costs = ExecutionCosts(4.0, 1.0, 5.0)
    for begin, end in month_edges(args.start, args.cutoff):
        view, first = sample(args.state, args.universe, begin, end)
        names, rows = scan(view, first, args.capital, costs, 1)
        hours.append((end - begin) // 3600)
        outcomes.append(rows)
        dates.append(begin)
        print(utc(begin), len(names), "positive", int((rows[:, 0] > 0).sum()), flush=True)
    params = rank(dates, outcomes, hours, args.capital)
    leaders = select(names, params)
    raw = int(params["speed"].argmax())
    record = dict(
        universe=args.universe,
        first=utc(args.start),
        cutoff=utc(args.cutoff),
        hours=sum(hours),
        capital=args.capital,
        costs=asdict(costs),
        lag=1,
        turn_floor=0.005,
        choices=len(names),
        eligible=int(params["eligible"].sum()),
        leaders=leaders,
        unconstrained=dict(rule=names[raw], rate=float(params["speed"][raw])),
    )
    atomic_json(args.output / "frozen.json", record)
    atomic_json(args.output / "rules.json", names)
    np.savez_compressed(args.output / "fit.npz", data=np.stack(outcomes), hours=hours, time=dates)
    print("locked", record["eligible"], leaders[:2], flush=True)


if __name__ == "__main__":
    main()
