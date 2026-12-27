from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import csv, math, sys
import numpy as np
from sim.liquid_panel import liquid_market
from sim.basket import utc, timestamp
from sim.rate_fit import month_edges
from sim.rate_audit import estimate, write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from matched_fills import Shortfall
from indexed_execution import Indexed
from ordered_annual import configure, PROGRAMS, NAMES
from minute_table import OUT
from reviewed_prices import DIRECTORY


def traced_slices(root, model, begin, end, strategy, reprice, phase, capture):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = unit
    rows = []
    trades = []
    contributions = {}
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
        block = np.zeros((len(p.time) - before, len(p.symbols), 10))
        capture[lo] = (p.symbols, block)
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
            goal = q.copy()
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
            cash_move = held * (op - previous) + q * (close - op)
            trade_cost = fee + (reserve if i + 1 == len(p.time) else 0.0)
            block[k, :, 0] = held * previous
            block[k, :, 1] = q * op
            block[k, :, 2] = cash_move
            block[k, :, 3] = funding
            block[k, :, 4] = trade_cost
            block[k, :, 5] = net
            block[k, :, 6] = decisions[cutoff] if scheduled else 0.0
            block[k, :, 7] = goal * op
            block[k, :, 8] = abs(trade) + (abs(q * close) if i + 1 == len(p.time) else 0.0)
            block[k, :, 9] = np.where(q < 0, -cash_move, 0.0)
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


HOME = OUT / "decision-effects"
STORAGE = DIRECTORY / "effects2"


def single_case(task):
    year, access, omit, stage, phases = task
    group = NAMES[1].removeprefix("confirm-") if stage in (0, 3) else NAMES[1]
    roots, model, months, first, last, quote = configure(year, omit, group, stage, access)
    settings = dict(model, reinvest=False)
    folder = OUT / f"{access}-{year}"
    proof = read(folder / "proof.json")
    assert digest(folder / "results.csv") == proof["sources"]["results.csv"]
    assert digest(folder / "daily.npz") == proof["sources"]["daily.npz"]
    with (folder / "results.csv").open(encoding="utf-8-sig") as f:
        results = list(csv.reader(f))[1:]
    daily = np.load(folder / "daily.npz", allow_pickle=False)["values"]
    eligible = {
        (int(r[4]), int(r[6])): i
        for i, r in enumerate(results)
        if r[1] == str(int(omit)) and r[2] == NAMES[1] and r[3] == PROGRAMS[stage] and r[5] == "固定"
    }
    assert len(eligible) == 18
    with (folder / "coins.csv").open(encoding="utf-8-sig") as f:
        coins = {tuple(row[:8]): float(row[8]) for row in list(csv.reader(f))[1:]}
    paths = []
    summary = []
    target = STORAGE / f"{access}-{year}-{int(omit)}"
    target.mkdir(exist_ok=True, parents=True)
    for phase in phases:
        schedule = {m.start: (m.view.panel.symbols, *m.plan(group, phase, 1)) for m in months}

        def plan(view, start):
            symbols, weights, step = schedule[int(view.panel.time[start - phase])]
            assert symbols == view.panel.symbols and step == 6
            return weights, step

        for delay in (0, 60, 180):
            i = eligible[phase, delay]
            key = results[i][:7]
            engine = Indexed(delay, settings["scenario"]["costs"], quote)
            capture = {}
            ledger, trades, totals = traced_slices(roots, settings, first, last, plan, engine, phase, capture)
            assert abs(math.fsum(r[1] for r in ledger) - float(results[i][10])) < 1.0e-6
            np.testing.assert_allclose(
                np.array([r[1] for r in ledger]).reshape(-1, 24).sum(1), daily[i], rtol=0, atol=1.0e-6
            )
            for sym, net in totals.items():
                assert abs(coins[(*key, sym)] - net) < 1.0e-6
            panels = {}
            for a, (names, x) in capture.items():
                movement, funding, cost, gain = x[:, :, 2:6].sum(axis=0).T
                np.testing.assert_allclose(gain, movement - funding - cost, rtol=0, atol=1.0e-6)
                p = utc(a)[:7]
                panels[p] = x
                panels[p + "-symbols"] = np.asarray(names)
                for j, s in enumerate(names):
                    row = x[:, j, :]
                    summary.append(
                        [
                            *key,
                            p,
                            s,
                            movement[j],
                            funding[j],
                            cost[j],
                            gain[j],
                            row[:, 1].mean(),
                            abs(row[:, 1]).mean(),
                            row[:, 8].sum(),
                            np.sum(row[:, 1] > 0),
                            np.sum(row[:, 1] < 0),
                        ]
                    )
            path = target / f"{stage}-{phase}-{delay}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    assert set(old.files) == set(panels) and all(
                        np.array_equal(old[k], v) for k, v in panels.items()
                    )
            else:
                with path.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, **panels)
                path.with_suffix(".part").replace(path)
            paths.append([path.name, digest(path)])
        print(year, access, omit, stage, phase, len(summary), flush=True)
    return summary, paths


def run(year, access, omit):
    assert access in ("observed", "ordered", "expanded", "refitted") and year in (2024, 2025, 2026)
    assert year == 2026 or not omit
    HOME.mkdir(exist_ok=True)
    jobs = [(year, access, omit, stage, range(6)) for stage in (0, 1, 2, 3)]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as ex:
        batch = list(ex.map(single_case, jobs))
    rows = sum([x[0] for x in batch], [])
    records = sum([x[1] for x in batch], [])
    label = f"{access}-{year}-{int(omit)}"
    assert len(rows) == 72 * 12 * 20 and len(records) == 72
    write_csv(
        HOME / (label + ".csv"),
        [
            "年度",
            "排除LAB",
            "组合",
            "方案",
            "启动",
            "仓位",
            "延迟",
            "月",
            "合约",
            "价格损益",
            "资金费支出",
            "执行成本",
            "净收益",
            "平均方向仓位",
            "平均名义额",
            "调仓额",
            "做多小时",
            "做空小时",
        ],
        rows,
    )
    frozen(
        HOME / (label + ".json"),
        dict(
            input=digest(OUT / f"{access}-{year}/proof.json"),
            report=digest(HOME / (label + ".csv")),
            paths=dict(records),
        ),
    )
    print(label, len(rows), len(records))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], bool(int(sys.argv[3])))
