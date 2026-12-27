from __future__ import annotations

from continuous_check import (
    FIRST,
    END,
    WARM,
    COSTS,
    month_edges,
    LOC,
    orders,
    ProcessPoolExecutor,
    get_context,
    np,
    load_panel,
    from_frame,
    read,
    load,
    HourlyMarket,
    HourlyPlan,
    settle_hourly,
    OUTPUT,
    write_csv,
    utc,
)
import math
from numba import njit


@njit(cache=True)
def measure_path(
    clock,
    opening,
    closing,
    funding,
    ticks,
    steps,
    minimum,
    notional,
    high,
    low,
    regular,
    alternate,
    gates,
    triggers,
    params,
    spread,
    slip,
    fee,
    capital,
):
    continuation, goal, maker, sizing, turn, band = params
    times, count = closing.shape
    quantity = np.zeros(count)
    planned = np.zeros(count)
    reserve = np.zeros(count)
    result = np.zeros(times)
    units = np.zeros((times, count))
    expense = np.zeros(times)
    paid = np.zeros(times)
    fills = np.zeros(times)
    price_effect = np.zeros((times, count))
    paid_by_name = np.zeros((times, count))
    cost_by_name = np.zeros((times, count))
    amounts = np.zeros((times, count))
    gross = np.zeros(times)
    available = capital
    per_leg = capital / count
    active = False
    was_active = False
    profitable = 0
    for i in range(times):
        stamp = clock[i]
        prior = available
        gain = 0.0
        use_hedge = continuation == 1 and i > 0 and (triggers[i] or (active and profitable >= 18))
        was_active = active
        active = use_hedge
        profitable = 0
        allow_exit = use_hedge or gates[i]
        for j in range(count):
            q = quantity[j]
            price = opening[i, j]
            last = closing[i, j]
            tick = ticks[i, j]
            previous = closing[i - 1, j] if i else price
            intent = alternate[i, j] if use_hedge else regular[i, j]
            target = intent * capital
            size = math.floor(abs(target) / price / steps[j] + 1.0e-9) * steps[j]
            change = (
                math.copysign(size, target) if size >= minimum[j] and size * price >= notional[j] else 0.0
            )
            cost = 0.0
            debit = q * funding[i, j]
            paid[i] += debit
            paid_by_name[i, j] = debit
            if sizing and not use_hedge:
                due = (stamp // 3600) % turn == 0
                restore = was_active
                adjust = (
                    abs(change - q) * price >= band * per_leg
                    or change * q < 0
                    or abs(q) * price > 1.2 * per_leg
                )
                if not restore and not (due and adjust):
                    change = q
            elif q * intent > 0 and abs(intent - planned[j]) < 1.0e-10:
                if not (continuation == 1 and stamp % 86400 == 0 and abs(q) * price > 1.2 * per_leg):
                    change = q
            trade = abs(change - q)
            if trade < minimum[j] - 1.0e-8 * steps[j] or (change != 0.0 and trade * price < notional[j]):
                change = q
                trade = 0.0
            if trade > 1.0e-10:
                cost = trade * price * ((slip + fee) / 1.0e4 + 0.5 * max(tick / price, spread / 1.0e4))
                expense[i] += cost
                cost_by_name[i, j] += cost
                fills[i] += 1
            start = q * (price - previous) + reserve[j] - cost - debit
            sold = False
            execution = last
            if allow_exit and change != 0.0:
                if use_hedge:
                    basis = (per_leg * goal / 1.0e4 - start + change * price) / (
                        change - abs(change) * maker / 1.0e4
                    )
                    target_price = max(price + tick, basis) if change > 0 else min(price - tick, basis)
                else:
                    target_price = price * (1.0 + math.copysign(goal, change) / 1.0e4)
                level = tick * (
                    math.ceil(target_price / tick) if change > 0 else math.floor(target_price / tick)
                )
                sold = high[i, j] >= level + tick * 0.999 if change > 0 else low[i, j] <= level - tick * 0.999
                if sold:
                    execution = level
                    maker_fee = abs(change) * execution * maker / 1.0e4
                    expense[i] += maker_fee
                    cost_by_name[i, j] += maker_fee
                    fills[i] += 1
                    start -= maker_fee
            quantity[j] = 0.0 if sold else change
            units[i, j] = quantity[j]
            planned[j] = intent
            gross[i] += abs(quantity[j]) * last
            reserve[j] = (
                abs(quantity[j]) * last * ((slip + fee) / 1.0e4 + 0.5 * max(tick / last, spread / 1.0e4))
            )
            leg = start + change * (execution - price) - reserve[j]
            amounts[i, j] = leg
            price_effect[i, j] = q * (price - previous) + change * (execution - price)
            gain += leg
            profitable += int(leg > 1.0e-9)
        available = prior + gain
        if available <= 0.0:
            result[i] = -prior
            break
        result[i] = gain
    expense[-1] += reserve.sum()
    cost_by_name[-1] += reserve
    return result, expense, paid, fills, gross, units, price_effect, paid_by_name, cost_by_name, amounts


def main():
    items = month_edges(FIRST, END)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(orders, items))
    source = load_panel(LOC, "1h", FIRST, END)
    market = from_frame(source, read(LOC / "quotes.json")["rules"])
    minute = load(LOC / "execution.npz", source)
    target = HourlyMarket(market, None, minute, 0, len(source.time))
    start = int((WARM - FIRST) // 3600)
    rows = []
    monthly = []
    for lag in (1, 2):
        names = list(records[-1][0][lag][1])
        choices = []
        for variant in names:
            first = []
            second = []
            gates = []
            trigger = []
            for data, profile in records:
                block, actions = data[lag]
                action = actions.get(variant, actions["原规则"])
                first.append(action[0])
                second.append(action[1])
                gates.append(block.limits)
                trigger.append(block.trigger)
            combined = HourlyPlan(
                np.vstack(first),
                np.vstack(second),
                np.concatenate(gates),
                np.concatenate(trigger),
                block.parameters,
            )
            from sim.strategy_replay import Targets

            pos = Targets(
                source.time,
                np.arange(len(source.time)),
                np.arange(len(source.time)),
                combined.primary[None],
                combined,
                combined.alternate[None],
                1,
                lag,
                0,
            )
            choices.append((variant, pos, profile))

        if lag != 1:
            continue
        cost = COSTS[0]
        benchmark = None
        for variant, pos, profile in choices:
            result = settle_hourly(target, pos, profile, 0, cost, 0)
            p = target.view.panel
            order = pos.prepared
            trace = measure_path(
                p.time,
                p.open,
                p.close,
                p.funding,
                np.broadcast_to(p.ticks, p.close.shape),
                market.step,
                market.minimum,
                market.min_amount,
                minute["hi"],
                minute["lo"],
                pos.proposals[0],
                pos.secondary[0],
                order.limits,
                order.trigger,
                order.parameters,
                cost.spread,
                cost.slippage,
                cost.commission,
                profile.capital,
            )
            np.testing.assert_array_equal(trace[0], result.hourly)
            np.testing.assert_allclose(trace[-1].sum(1), result.hourly, atol=1.0e-7)
            if benchmark is None:
                benchmark = trace
            else:
                np.testing.assert_array_equal(trace[0][:start], benchmark[0][:start])
            earned = trace[0][start:] - benchmark[0][start:]
            extra = trace[6][start:] - benchmark[6][start:]
            costs = benchmark[8][start:] - trace[8][start:]
            funding = benchmark[7][start:] - trace[7][start:]
            changes = trace[-1][start:] - benchmark[-1][start:]
            np.testing.assert_allclose(
                (extra + costs + funding).sum(0), changes.sum(0), atol=1.0e-6, rtol=0.0
            )
            weights = abs(trace[5][start:] - benchmark[5][start:]) * p.close[start:]
            for col, code in enumerate(p.symbols):
                rows.append(
                    [
                        variant,
                        code,
                        extra[:, col].sum(),
                        costs[:, col].sum(),
                        funding[:, col].sum(),
                        changes[:, col].sum(),
                        (weights[:, col] > 1.0e-7).sum(),
                        weights[:, col].mean(),
                    ]
                )
            delta = earned.reshape(-1, 24).sum(1)
            for i, x in enumerate(delta):
                lo = i * 24
                part = slice(lo, lo + 24)
                monthly.append(
                    [
                        variant,
                        utc(p.time[start + lo])[:10],
                        x,
                        extra[part].sum(),
                        costs[part].sum(),
                        funding[part].sum(),
                        weights[part].sum(1).mean(),
                        np.sum(weights[part].sum(1) > 1.0e-7),
                    ]
                )
            if variant == "按近况选择":
                print(
                    "hours",
                    len(earned),
                    "delta",
                    earned.sum(),
                    "parts",
                    extra.sum(),
                    costs.sum(),
                    funding.sum(),
                    flush=True,
                )
                print(
                    "best",
                    np.sort(delta)[-3:],
                    "worst",
                    np.sort(delta)[:3],
                    "after",
                    earned.sum() - np.sort(delta)[-3:].sum(),
                )
                print(
                    sorted(
                        [(s, round(changes[:, j].sum(), 3)) for j, s in enumerate(p.symbols)],
                        key=lambda x: -x[1],
                    )[:6]
                )
    write_csv(
        OUTPUT / "v7-contributors.csv",
        ["版本", "合约", "价格增量", "成本节省", "资金费节省", "净增量", "持仓变化时长", "平均仓位差金额"],
        rows,
    )
    write_csv(
        OUTPUT / "v7-days.csv",
        ["版本", "日期 UTC", "净增量", "价格增量", "成本节省", "资金费节省", "持仓变化金额", "持仓差异小时"],
        monthly,
    )


if __name__ == "__main__":
    main()
