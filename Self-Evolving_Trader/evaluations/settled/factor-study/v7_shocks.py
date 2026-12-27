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
    events = np.zeros(times, dtype=np.int8)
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
        events[i] = 1 if use_hedge and not was_active else 2 if use_hedge else 3 if was_active else 0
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
    return (
        result,
        expense,
        paid,
        fills,
        gross,
        units,
        price_effect,
        paid_by_name,
        cost_by_name,
        amounts,
        events,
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

        if lag != 1:
            continue
        base = original
        sc = target.view
        p = sc.panel

        def run(plan, maximum):
            params = plan.prepared
            cost = COSTS[0]
            return measure_path(
                p.time,
                p.open,
                p.close,
                p.funding,
                np.broadcast_to(p.ticks, p.close.shape),
                sc.step,
                sc.minimum,
                sc.min_amount,
                minute["hi"],
                minute["lo"],
                plan.proposals[0],
                plan.secondary[0],
                params.limits,
                params.trigger,
                params.parameters,
                cost.spread,
                cost.slippage,
                cost.commission,
                profile.capital,
                0,
                1,
                maximum,
            )

        control = run(base, 9999)
        stay = run(base, 0)
        adaptive = run(senior, 9999)
        unit = 10000.0
        for label, after, wanted in (("关闭临时策略", stay, 0.1413814), ("按近况选择", adaptive, 0.0066)):
            assert abs(np.mean(after[0][start:]) - wanted) < 0.0001
            diff = after[0] - control[0]
            dd = after[5] - control[5]
            event = control[10].copy()
            event[(event == 0) & (np.any(abs(dd) > 1.0e-8, axis=1))] = 4
            for k, phase in enumerate(("相同持仓", "首次切换", "临时延长", "恢复当期", "后续仓位差异")):
                ids = np.flatnonzero(event == k)
                ids = ids[ids >= start]
                group = event[start:] == k
                impact = diff[ids].sum()
                summary = [
                    label,
                    phase,
                    len(ids),
                    impact,
                    control[1][ids].sum() - after[1][ids].sum(),
                    control[3][ids].sum(),
                    after[3][ids].sum(),
                    np.sum(diff[ids] > 1.0e-6),
                    np.sum(diff[ids] < -1.0e-6),
                ]
                rows.append(summary)
                if label == "关闭临时策略":
                    print(phase, summary[2], *[round(x, 3) for x in summary[3:]], flush=True)
                for idx in ids:
                    if k == 0 and abs(diff[idx]) < 1.0e-8:
                        continue
                    monthly.append(
                        [
                            label,
                            utc(p.time[idx]),
                            phase,
                            control[0][idx],
                            after[0][idx],
                            diff[idx],
                            control[1][idx],
                            after[1][idx],
                            control[3][idx],
                            after[3][idx],
                            control[2][idx],
                            after[2][idx],
                        ]
                    )
            days = diff[start:].reshape(-1, 24).sum(1)
            print(
                label,
                "total",
                diff[start:].sum(),
                "drop3",
                days.sum() - np.sort(days)[-3:].sum(),
                "prices",
                (after[6][start:] - control[6][start:]).sum(),
                "fees",
                (control[1][start:] - after[1][start:]).sum(),
            )
    write_csv(
        OUTPUT / "v7-shock-events.csv",
        [
            "策略",
            "阶段",
            "时段数",
            "净增量",
            "现金交易成本节省",
            "对照成交",
            "试验成交",
            "改善时段",
            "恶化时段",
        ],
        rows,
    )
    write_csv(
        OUTPUT / "v7-shock-time.csv",
        [
            "策略",
            "开始 UTC",
            "阶段",
            "对照净额",
            "改动净额",
            "增量",
            "对照成本",
            "改动成本",
            "对照成交",
            "新成交",
            "原资金费",
            "改动资金费",
        ],
        monthly,
    )


if __name__ == "__main__":
    main()
