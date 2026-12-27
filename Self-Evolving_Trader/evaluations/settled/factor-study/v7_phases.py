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
from dataclasses import replace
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
    offset,
    live,
    maximum,
):
    continuation, goal, maker, sizing, cycle, width = params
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
    runlength = 0
    active = False
    was_active = False
    profitable = 0
    for i in range(times):
        stamp = clock[i]
        turn = 24 if stamp < WARM else cycle
        band = 0.55 if stamp < WARM else width
        prior = available
        gain = 0.0
        use_hedge = continuation == 1 and i > 0 and (triggers[i] or (active and profitable >= 18))
        if stamp >= WARM and runlength >= maximum:
            use_hedge = False
        runlength = runlength + 1 if use_hedge else 0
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
                due = (stamp // 3600) % turn == (offset if stamp >= WARM else 0)
                restore = was_active
                adjust = (
                    abs(change - q) * price >= band * per_leg
                    or change * q < 0
                    or abs(q) * price > 1.2 * per_leg
                )
                if not restore and not (due and adjust):
                    change = q
            elif q * intent > 0 and ((live == 1 and stamp >= WARM) or abs(intent - planned[j]) < 1.0e-10):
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


def performance(target, plan, profile, cost, delay, start, offset, live, maximum):
    from types import SimpleNamespace

    p = target.view.panel
    v = target.view
    cache = target.minute
    opening = {0: p.open, 60: cache["minute"], 180: cache["late"]}[delay]
    params = plan.prepared
    returns, fees, paid, orders, gross, *_ = measure_path(
        p.time,
        opening,
        p.close,
        p.funding,
        np.broadcast_to(p.ticks, p.close.shape),
        v.step,
        v.minimum,
        v.min_amount,
        cache["hi"],
        cache["lo"],
        plan.proposals[0],
        plan.secondary[0],
        params.limits,
        params.trigger,
        params.parameters,
        cost.spread,
        cost.slippage,
        cost.commission,
        profile.capital,
        offset,
        live,
        maximum,
    )
    assert (returns.cumsum() + 10000.0).min() > 0.0
    return SimpleNamespace(
        hourly=returns,
        failure=len(returns),
        orders=orders[start:].sum(),
        fee=fees[start:].sum(),
        funding=paid[start:].sum(),
        gross=gross[start:].sum(),
    )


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

        strategies = {key: plan for key, plan, account in choices}
        original = strategies["原规则"]
        senior = strategies["按近况选择"]
        primitive = original.prepared.parameters
        assert primitive[-1] == 0.55 and primitive[-2] == 24
        choices2 = []
        for key, base, presets in (
            ("原规则", original, (24,)),
            ("按近况选择", senior, (24,)),
            ("延长间隔", original, (72,)),
            ("延长间隔并减仓", senior, (72,)),
        ):
            for step in presets:
                for shift in range(step):
                    selected = replace(
                        base, prepared=replace(base.prepared, parameters=(*primitive[:-2], step, 0.55))
                    )
                    choices2.append((key, selected, shift, 1, 9999))
        for tag, pick in (
            ("原规则", original),
            ("仅常规仓位应用", replace(original, proposals=senior.proposals)),
            ("仅剧烈波动时应用", replace(original, secondary=senior.secondary)),
            ("按近况选择", senior),
            ("首次反转减半", replace(original, secondary=0.5 * original.secondary)),
        ):
            choices2.append((tag + "历史核对", pick, 0, 0, 9999))
            for maximum in (0, 1, 2, 9999):
                choices2.append((tag + "连续上限" + str(maximum), pick, 0, 1, maximum))
        choices2.extend(
            [
                (
                    "最小调仓比例65%",
                    replace(
                        original, prepared=replace(original.prepared, parameters=(*primitive[:-1], 0.65))
                    ),
                    shift,
                    1,
                    9999,
                )
                for shift in range(24)
            ]
        )
        for cost in COSTS:
            for delay in (0, 60, 180):
                benchmark = None
                for tag, proposal, offset, live, cap in choices2:
                    variant = tag + "@" + str(offset)
                    proposal = replace(
                        proposal,
                        proposals=np.concatenate(
                            [original.proposals[:, :start], proposal.proposals[:, start:]], axis=1
                        ),
                        secondary=np.concatenate(
                            [original.secondary[:, :start], proposal.secondary[:, start:]], axis=1
                        ),
                    )
                    result = performance(target, proposal, profile, cost, delay, start, offset, live, cap)
                    if tag in ("原规则历史核对", "按近况选择历史核对"):
                        exact = settle_hourly(target, proposal, profile, 0, cost, delay)
                        np.testing.assert_array_equal(result.hourly, exact.hourly)
                    assert result.failure == len(source.time)
                    path = result.hourly[start:]
                    if benchmark is None:
                        benchmark = path
                    back = 10000.0 + np.r_[0.0, path.cumsum()]
                    change = path - benchmark
                    dd = (1.0 - back / np.maximum.accumulate(back)).max()
                    whole = result.hourly
                    rows.append(
                        [
                            lag,
                            cost.spread,
                            delay,
                            variant,
                            len(path),
                            path.mean(),
                            change.mean(),
                            dd,
                            result.orders,
                            result.fee,
                            result.funding,
                            result.gross / len(path),
                            path.sum(),
                        ]
                    )
                    for a, b in items[4:]:
                        mask = (source.time[start:] >= a) & (source.time[start:] < b)
                        monthly.append(
                            [
                                utc(a)[:7],
                                lag,
                                cost.spread,
                                delay,
                                variant,
                                mask.sum(),
                                path[mask].sum(),
                                change[mask].sum(),
                            ]
                        )
    write_csv(
        OUTPUT / "v7-phases.csv",
        [
            "信号滞后",
            "价差",
            "延迟",
            "对照",
            "小时",
            "每小时净收益",
            "相对原版",
            "回撤",
            "核对期笔数",
            "核对期费用",
            "核对期资金费",
            "核对期平均仓位",
            "核对期净收益",
        ],
        rows,
    )
    write_csv(
        OUTPUT / "v7-phases-months.csv",
        ["月份", "信号滞后", "价差", "延迟", "对照", "时长", "净收益", "相对原版"],
        monthly,
    )
    print(len(rows), len(monthly))


if __name__ == "__main__":
    main()
