from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read
from sim.basket import utc, timestamp
from sim.liquid_panel import liquid_market
from sim.rate_audit import trace_offset, estimate, write_csv
from sim.rate_fit import month_edges
from sim.validate_accounts import load_models, periods
from assemble import ROOT, POOLS
from without_lab import BASE as OMIT, TRAIN, SOURCES
from iteration_study import CACHE, MARKS

STORE = ROOT / "iteration/rollover"
PLAN = read(STORE / "criteria.json")
FIX = "2e49ee67f2777e8553711f933c96aa350ac554c5fe4ba710ff5ab828ce597866"


def intersection(roots, markets):
    result = {}
    for left, right in zip(markets, markets[1:]):
        stamp = right.start
        assert left.end == stamp
        filtered = read(roots[int(utc(stamp)[:4])] / "pool.json")
        (entry,) = [r for r in filtered["cohorts"] if timestamp(r["asof"]) == stamp]
        asof = timestamp(entry["source_end"])
        assert asof < stamp - 1 and entry["symbols"][:20] == list(right.view.panel.symbols)
        matches = {}
        for k, name in enumerate(left.view.panel.symbols):
            if name not in right.view.panel.symbols:
                continue
            j = right.view.panel.symbols.index(name)
            valid = left.view.live[-1, k] and right.view.live[right.initial, j]
            if (
                valid
                and left.view.step[k] == right.view.step[j]
                and left.view.minimum[k] == right.view.minimum[j]
            ):
                matches[name] = utc(asof)
        result[stamp] = matches
    return result


def source(year, removed, group):
    assert not removed or year == 2026
    roots = SOURCES if removed else POOLS
    input_ = dict(CACHE)
    if removed:
        input_[2026] = TRAIN
    a = timestamp(str(year) + "-01-01")
    b = min(timestamp(str(year + 1) + "-01-01"), timestamp("2026-12-25"))
    folder = OMIT if removed else ROOT
    _, models = load_models(folder / "models", [group])
    markets = list(periods(roots, input_, models, a, b, MARKS if not removed else {}))
    return roots, models[group], markets, intersection(roots, markets), a, b


def policy(markets, model, phase, lag):
    inputs = {m.start: (m.view.panel.symbols, *m.plan(model, phase, lag)) for m in markets}

    def signal(view, first):
        k = int(view.panel.time[first - phase])
        symbols, raw, interval = inputs[k]
        assert symbols == view.panel.symbols and interval == 6
        return raw, interval

    return signal


def continuity(root, model, begin, end, strategy, reprice, phase, shared_months):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = unit
    rows = []
    trades = []
    contributions = {}
    moved = {}
    crossings = []
    lowest = unit
    logs = []
    for lo, hi in month_edges(begin, end):
        source = root[int(utc(lo)[:4])] if isinstance(root, dict) else root
        view = liquid_market(source, lo, hi, len(model["spec"]["symbols"]))
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        decisions, interval = strategy(view, before + phase)
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        settlement = shared_months.get(hi, {})
        eligible = np.array([name in settlement for name in p.symbols], dtype=bool)
        if moved and not set(moved).issubset(set(p.symbols)):
            raise ValueError("跨月目标不存在")
        for j, name in enumerate(p.symbols):
            if name in moved:
                qty, mark, heldover = moved[name]
                if not np.isclose(mark, previous[j], atol=1e-8, rtol=0):
                    raise ValueError("跨月参考价格不一致")
                if not view.live[before, j] or abs(qty / view.step[j] - round(qty / view.step[j])) > 1.0e-6:
                    raise ValueError("跨月持仓不再符合交易单位")
                held[j] = qty
                reserve[j] = heldover
        moved = {}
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
            scheduled = k >= phase and (k - phase) % interval == 0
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
                    for j in np.flatnonzero((abs(q) > 0) & ~eligible):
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
            stress = capital + q @ (np.where(q > 0, p.low[i], p.high[i]) - close)
            lowest = min(lowest, stress)
            if capital <= 0:
                raise ValueError("净值耗尽")
            if k <= phase:
                logs.append(
                    [
                        utc(ts),
                        float(net.sum()),
                        float(held @ (op - previous) + q @ (close - op)),
                        float(funding.sum()),
                        float(fee.sum()),
                        float(abs(held) @ previous),
                        float(abs(q) @ close),
                    ]
                )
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
            name = p.symbols[j]
            if eligible[j]:
                moved[name] = (held[j], previous[j], reserve[j])
                crossings.append(
                    [utc(hi), name, float(held[j]), float(previous[j]), float(reserve[j]), settlement[name]]
                )
                continue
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
    assert not moved and abs(sum(x[1] for x in rows) - sum(contributions.values())) < 1.0e-6
    return rows, trades, contributions, crossings, logs, lowest


def results(item):
    year, omit, group, phase = item
    roots, model, markets, retain, a, b = source(year, omit, group)
    records = []
    details = []
    for lag in (1, 2):
        signals = policy(markets, group, phase, lag)
        settings = (
            [
                ("常规", model["scenario"]["costs"]),
                ("提高成本", dict(spread=10.0, slippage=3.0, commission=5.0)),
            ]
            if lag == 1
            else [("晚一小时", model["scenario"]["costs"])]
        )
        for scenario, costs in settings:
            for cap in ("固定", "复投"):
                params = dict(
                    model,
                    reinvest=cap == "复投",
                    lag_hours=lag,
                    scenario=dict(model["scenario"], costs=costs),
                )
                base, orders, coins = trace_offset(roots, params, a, b, signals, None, None, phase)
                if year == 2026 and phase == 0 and cap == "固定":
                    trial = continuity(roots, params, a, b, signals, None, phase, {})
                    assert trial[0] == base and trial[1] == orders and trial[2] == coins
                alt, actions, contrib, crossings, cuts, adverse = continuity(
                    roots, params, a, b, signals, None, phase, retain
                )
                assert len(alt) == len(base) == (b - a) // 3600 and set(coins) == set(contrib)
                position = {}
                for record in actions:
                    symbol = record[1]
                    position[symbol] = position.get(symbol, 0.0) + record[2]
                assert all(abs(v) < 1.0e-6 for v in position.values())
                hrs = len(base)
                outcome = []
                for label, book, trades in (("月底平仓", base, orders), ("共同合约续持", alt, actions)):
                    pnl = np.array([r[1] for r in book])
                    curve = 10000.0 + np.r_[0.0, pnl.cumsum()]
                    dd = 1.0 - curve / np.maximum.accumulate(curve)
                    np.testing.assert_allclose(curve[1:], [r[2] for r in book], atol=1e-6, rtol=0.0)
                    outcome.append(
                        [
                            pnl.sum(),
                            dd.max(),
                            sum(r[4] for r in trades),
                            sum(r[5] for r in book),
                            len(trades),
                            sum(r[3] for r in book) / hrs,
                        ]
                    )
                diff = np.subtract(*outcome[::-1])
                key = [year, int(omit), group, phase, cap, scenario]
                records.append(
                    [
                        *key,
                        hrs,
                        len(crossings),
                        outcome[0][0] / hrs,
                        outcome[1][0] / hrs,
                        diff[0] / hrs,
                        (diff[0] + diff[2] + diff[3]) / hrs,
                        -diff[2] / hrs,
                        -diff[3] / hrs,
                        outcome[0][1],
                        outcome[1][1],
                        -int(diff[4]),
                        diff[5],
                        adverse,
                    ]
                )
                if cap == "固定" and scenario == "常规":
                    details.extend([*key, *event] for event in crossings)
    print(year, group[:10], phase, len(records), flush=True)
    return records, details


def main():
    assert digest(STORE / "criteria.json") == FIX
    tasks = [
        (y, remove, n, i)
        for y, remove in ([(y, False) for y in range(2022, 2027)] + [(2026, True)])
        for n in PLAN["models"]
        for i in PLAN["phases"]
    ]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(results, tasks))
    rows = sum([x[0] for x in out], [])
    changed = sum([x[1] for x in out], [])
    assert len(rows) == 432
    key = ["年份", "移除LAB", "模型", "月初启动小时", "仓位", "情景"]
    write_csv(
        STORE / "annual.csv",
        [
            *key,
            "自然小时",
            "延续合约数",
            "基线每小时",
            "续持每小时",
            "每小时增量",
            "价格",
            "交易成本节省",
            "资金费节省",
            "基线回撤",
            "续持回撤",
            "减少订单数",
            "名义持仓变化",
            "最低不利净值",
        ],
        rows,
    )
    write_csv(
        STORE / "positions.csv",
        [*key, "生效时点", "合约", "保留数量", "上期末价", "期末退出准备金", "名单截止"],
        changed,
    )
    print(len(rows), len(changed), min(r[-1] for r in rows))


if __name__ == "__main__":
    main()
