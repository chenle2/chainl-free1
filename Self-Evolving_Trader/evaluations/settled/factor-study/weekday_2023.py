from __future__ import annotations
import csv, hashlib, math, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from matched_fills import Shortfall, LIMIT
from ordered_exit import validate, POLICY
from earlier_model import verify
from tape_correction import selected as datesets, prices as reserve_rates
from reviewed_prices import restored
from sim.rate_fit import sample
from indexed_execution import Indexed
from sim.rate_audit import estimate, write_csv
from sim.rate_fit import month_edges
from sim.basket import utc, timestamp
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from weekday_check import sample_month, FOLDER, MODEL
from weekly_reprice import traced, TAGS, arms
from weekday_extra import NAMES, arms_extended
from minute_table import OUT, RULE, SIGNATURE

DEST = OUT / "weekday"


def trace_schedule(view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance):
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


def monthly(spec):
    a, b, access = spec
    t, market, raw = sample_month((a, b))
    live, first = sample(datesets()[int(t[:4])], "20", a, b)
    assert (
        first == market.initial
        and live.panel.symbols == market.view.panel.symbols
        and np.array_equal(live.panel.time, market.view.panel.time)
    )
    grid = market.view.panel.time[market.initial :]
    items, hashes, days, coins, reports, failed, closing = [], [], [], [], [], [], []
    extras = arms_extended(market, raw)
    if access == "observed":
        selected = raw
        revised = extras
    else:
        from earlier_model import further_week

        selected, revised = further_week(market, live, "expanded")
    with (FOLDER / "baseline.csv").open(encoding="utf-8-sig") as f:
        reference = {(int(r[1]), r[2]): float(r[5]) for r in list(csv.reader(f))[1:] if r[0] == t}
    with (FOLDER / "extended-orders.csv").open(encoding="utf-8-sig") as f:
        reference.update({(int(r[1]), r[2]): float(r[5]) for r in list(csv.reader(f))[1:] if r[0] == t})
    names = ("原调仓", "弱日跳过", "保留首次调仓", *NAMES)
    data = DEST / "chronological-weekdays.csv"
    proof = read(DEST / "chronological.json")
    assert digest(data) == proof["weekdays"] and proof["markets"] == digest(OUT / "refit-2023.json")
    with data.open(encoding="utf-8-sig") as f:
        new_choice = {int(r[1]): (int(r[5]), int(r[6])) for r in list(csv.reader(f))[1:] if r[0] == t}
    assert len(new_choice) == 48
    weeks = (grid // 86400 + 3) % 7
    for phase in range(48):
        for i, style in enumerate((*TAGS, *NAMES)):
            prices = extras[style] if i >= 3 else raw
            schedule = arms(grid, t, phase, min(2, i))
            primal = reference.get((phase, names[i]))
            baseline, _, _ = traced(market.view, MODEL, a, b, prices, schedule, None, phase, 10000.0)
            anchor = float(sum(row[1] for row in baseline))
            if primal is None:
                assert t.startswith("2023-")
                primal = anchor
            assert abs(anchor - primal) < 1.0e-6
            session = arms(grid, t, phase, 0)
            if i == 1:
                schedule = session & (weeks != new_choice[phase][0])
            if i >= 2:
                ordinary = session & (weeks != new_choice[phase][1])
                ordinary[phase] = True
                assert np.array_equal(ordinary, schedule)
            for lag in RULE["times"]:
                engine = Indexed(
                    lag, MODEL["scenario"]["costs"], reserve_rates if t.startswith("2023-") else restored
                )
                prefix = [t, phase, style, lag]
                try:
                    rows, trades, contrib = trace_schedule(
                        live,
                        MODEL,
                        a,
                        b,
                        revised[style] if i >= 3 else selected,
                        schedule,
                        engine,
                        phase,
                        10000.0,
                    )
                except Shortfall as e:
                    failed.append([*prefix, str(e)])
                    continue
                closing.extend([*prefix, *r] for r in engine.closing)
                net = np.array([r[1] for r in rows])
                nav = 10000 + np.r_[0, net.cumsum()]
                dd = 1 - nav / np.maximum.accumulate(nav)
                assert len(grid) == len(rows) and nav.min() > 0 and len(trades) == len(engine.records)
                assert abs(net.sum() - math.fsum(contrib.values())) < 1.0e-6
                counts = [engine.tally[k] for k in ("minute", "close", "extended", "estimated", "expired")]
                assert counts[3] == 0 and sum(counts) == len(trades)
                offsets = [
                    timestamp(r[5]) - timestamp(r[0])
                    for r in engine.records
                    if r[5] and timestamp(r[0]) % 3600 == 0
                ]
                assert not offsets or (min(offsets) >= lag and max(offsets) < lag + LIMIT["entry"] * 60)
                gap = math.fsum(abs(r[3] - r[4]) * r[6] for r in engine.messages)
                turnover = math.fsum(abs(r[2] * r[3]) for r in engine.records)
                items.append(
                    [
                        *prefix,
                        len(grid),
                        primal,
                        net.sum(),
                        100 * dd.max(),
                        len(trades),
                        math.fsum(r[4] for r in trades),
                        math.fsum(r[5] for r in rows),
                        *counts,
                        max(offsets, default=0),
                        int(schedule.sum()),
                        LIMIT["entry"] * 60,
                        engine.tally["部分"],
                        engine.tally["未成交"],
                        gap,
                        turnover,
                        math.fsum(r[3] for r in rows) / len(grid),
                    ]
                )
                days.extend(
                    [*prefix, utc(a + j * 86400)[:10], float(v)]
                    for j, v in enumerate(net.reshape(-1, 24).sum(1))
                )
                coins.extend([*prefix, s, v] for s, v in contrib.items() if v != 0.0)
                hashes.append([*prefix, hashlib.sha256(repr(engine.records).encode()).hexdigest(), *counts])
                reports.extend([*prefix, *r] for r in engine.messages)
    print(t, len(items), len(reports), len(failed), flush=True)
    return items, hashes, days, coins, reports, failed, closing


def execute(year, access):
    assert year in (2023, 2024) and access == "chronological"
    validate()
    identity = verify()
    dates = month_edges(
        timestamp(f"{year}-01-01"), min(timestamp(f"{year + 1}-01-01"), timestamp(RULE["date"]))
    )
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executor:
        blocks = list(executor.map(monthly, [(a, b, access) for a, b in dates]))
    items, hashes, days, coins, reports, failed, closing = [sum([r[i] for r in blocks], []) for i in range(7)]
    assert len(items) + len(failed) == len(blocks) * 48 * 5 * len(RULE["times"])
    prefix = ["月份", "启动", "方案", "延迟"]
    fields = ["首分钟", "预定平仓", "多分钟", "容量受限估价", "到期"]
    names = {}
    label = f"week{year}-{access}"
    for suffix, header, data in [
        (
            "",
            [
                "时长",
                "参考净收益",
                "重算净收益",
                "回撤%",
                "订单数",
                "交易扣减",
                "资金费",
                *fields,
                "最大偏移秒",
                "调仓次数",
                "报价窗口",
                "部分成交",
                "未成交",
                "未成交名义额",
                "调仓名义额",
                "平均持仓",
            ],
            items,
        ),
        ("-sources", ["成交记录SHA256", *fields], hashes),
        ("-daily", ["日期", "净收益"], days),
        ("-coins", ["币种", "净收益"], coins),
        (
            "-gaps",
            ["时间", "合约", "原持仓", "目标", "成交后", "成交数量", "参考价", "状态", "资金限制"],
            reports,
        ),
        ("-issues", ["原因"], failed),
        ("-closing", ["时间", "合约", "数量", "成交价", "耗时秒", "名义额", "成本"], closing),
    ]:
        name = label + suffix + ".csv"
        write_csv(DEST / name, [*prefix, *header], data)
        names[name] = digest(DEST / name)
    frozen(
        DEST / (label + ".json"),
        dict(proof=names, criteria=POLICY, inputs=identity, rows=len(items), failed=len(failed)),
    )
    print(year, access, len(items), len(reports), len(failed))


if __name__ == "__main__":
    execute(int(sys.argv[1]), sys.argv[2])
