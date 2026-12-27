from __future__ import annotations

from sim.rate_fit import inventory
from sim.signals import changes, volatility
from sim.market_state import signals, describe
from rebound_estimator import (
    CACHE,
    POOLS,
    MARKS,
    ROOT,
    NAMES,
    FEES,
    load_models,
    periods,
    normalized,
    RULE,
    OUTPUT,
    write_csv,
    utc,
    timestamp,
    month_edges,
    frozen,
    digest,
)
from rebound_cost import hurdle
from rebound_diagnosis import cash
import csv, math
from dataclasses import replace
import numpy as np

D = OUTPUT / "diagnosis"
FULL = OUTPUT / "standard"
ECON = OUTPUT / "economics/standard"
METHODS = (
    "原策略",
    "量价与持仓评分",
    "直接预测相对收益",
    "直接预测且核对费用",
    "目标各占一半",
    "仅保留方向和仓位一致部分",
)


def common_path(market, phase, reference, proposed, when):
    p = market.view.panel
    start = market.initial + phase
    slot = when - 2
    assert (when - start) % 6 == 0 and when + 6 <= len(p.time)
    assigned = reference[0].copy()
    assigned[slot] = proposed
    target = (assigned, 6)
    totals, units = inventory(
        market.view, assigned, start, 6, 10000.0, 10000.0, FEES[0], 1, 0.005, 0.0025, 0.25
    )
    assert totals[6] <= 1.0001
    position = cash(market, phase, target)
    i = when - start
    before = units[i - 1, 2:] if i else np.zeros(len(p.symbols))
    nav = 10000.0 + math.fsum(totals[0][:i])
    net = totals[0][i : i + 6]
    remaining = market.stop_index(phase, 10000.0, np.r_[np.zeros(phase), totals[0]], units)
    assert remaining >= phase + i + 6
    trajectory = np.r_[nav, nav + net.cumsum()]
    dd = (1.0 - trajectory / np.maximum.accumulate(trajectory)).max()
    breakdown = position[i : i + 6].sum(0)
    np.testing.assert_allclose(net.sum(), breakdown[:, 0].sum(), rtol=0, atol=1e-6)
    return before, units[i, 2:], nav, dd, breakdown


def examine(event):
    stamp = timestamp(event[2])
    phase = int(event[1])
    tag = event[2][:7]
    start, stop = next(
        r for r in month_edges(timestamp("2026-01-01"), timestamp("2026-12-25")) if r[0] <= stamp < r[1]
    )
    name = NAMES[1]
    _, models = load_models(ROOT / "models", [name])
    m = next(periods(POOLS, CACHE, models, start, stop, MARKS))
    m = replace(m, models={name: dict(m.models[name], reinvest=False)})
    k = m.initial + (stamp - start) // 3600
    slot = k - 2
    p = m.view.panel
    assert p.time[slot] + 3600 == stamp - 3600
    with np.load(ECON / (tag + ".npz"), allow_pickle=False) as npz:
        predicted = npz["pred"]
        assert list(npz["symbols"]) == list(p.symbols) and npz["until"] < p.time[slot]
    base = m.plan(name, phase, 1)
    short = m.alternative[name]
    targets = [base[0][slot]]
    forecasts = []
    for i in (0, 1):
        amended = replace(short, scores=normalized(short.scores) + RULE["tilt"] * normalized(predicted[i]))
        alt = replace(m, alternative={name: amended}).plan(name, phase, 1)
        targets.append(alt[0][slot])
        if i == 1:
            approved = hurdle(m.view, base[0], alt[0], predicted[1], np.array([slot]))
            targets.append(approved[slot])
    ref, amend = targets[:2]
    targets.extend(
        [0.5 * (ref + amend), np.where(ref * amend > 0, np.sign(ref) * np.minimum(abs(ref), abs(amend)), 0.0)]
    )
    nz = np.flatnonzero(abs(amend - ref) > 1.0e-8)
    assert len(nz)
    notes = []
    spreads = []
    context = signals(p, np.full((*p.close.shape, 4), np.nan))
    condition = describe(context, slot)
    scale = volatility(changes(np.log(p.close), 1), 168)
    for j in nz:
        forecasts.append(
            [
                event[2],
                p.symbols[j],
                ref[j],
                amend[j],
                predicted[0, slot, j] * scale[slot, j] * np.sqrt(6.0),
                predicted[1, slot, j],
                p.close[slot, j] / p.close[slot - 168, j] - 1.0,
                p.close[slot, j] / p.close[slot - 24, j] - 1.0,
                scale[slot, j],
                context.imbalance[slot, j],
                context.funding[slot, j],
                p.close[k + 5, j] / p.open[k, j] - 1.0,
            ]
        )
    marker = None
    for op, weights_ in zip(METHODS, targets, strict=True):
        old, new, nav, dd, by = common_path(m, phase, base, weights_, k)
        if marker is None:
            marker = (old.copy(), nav, by.copy())
        np.testing.assert_array_equal(marker[0], old)
        assert marker[1] == nav
        improvement = by[:, 0] - marker[2][:, 0]
        notes.append(
            [
                event[2],
                phase,
                condition["regime"],
                op,
                nav,
                *by.sum(0)[:5],
                dd,
                improvement.sum(),
                float(event[8]),
            ]
        )
        for j, sym in enumerate(p.symbols):
            if max(abs(old[j]), abs(new[j])) < 1e-9 and not abs(improvement[j]) > 1.0e-8:
                continue
            spreads.append(
                [event[2], op, sym, old[j], new[j], weights_[j], by[j, 0], improvement[j], *by[j, 1:5]]
            )
    return notes, spreads, forecasts


def main():
    D.mkdir(parents=True, exist_ok=True)
    with (FULL / "windows.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in list(csv.reader(f))[1:]
            if r[0] == "量价和持仓复核" and r[2].startswith("2026") and r[5] == "1"
        ]
    ordered = sorted(rows, key=lambda r: float(r[8]))
    records = [examine(r) for r in (ordered[0], ordered[-1])]
    outcomes, coins, decision = [sum((r[i] for r in records), []) for i in range(3)]
    write_csv(
        D / "outcomes.csv",
        [
            "开始",
            "相位",
            "阶段",
            "方案",
            "开始净值",
            "净收益",
            "价格",
            "资金费",
            "交易成本",
            "成交额",
            "回撤",
            "单次增量",
            "完整路径增量",
        ],
        outcomes,
    )
    write_csv(
        D / "assets.csv",
        [
            "开始",
            "方案",
            "合约",
            "期初数量",
            "成交后数量",
            "目标权重",
            "净贡献",
            "相对原策略增量",
            "价格",
            "资金费",
            "费用",
            "成交额",
        ],
        coins,
    )
    write_csv(
        D / "predictions.csv",
        [
            "开始",
            "合约",
            "原目标",
            "新目标",
            "风险调整后反推收益",
            "直接预测收益",
            "前一周",
            "前一天",
            "风险",
            "主动量",
            "资金费",
            "实际六小时价格变动",
        ],
        decision,
    )
    frozen(
        D / "receipt.json",
        dict(
            inputs=digest(FULL / "windows.csv"),
            models=digest(ECON / "receipts.json"),
            files={f.name: digest(f) for f in sorted(D.glob("*.csv"))},
        ),
    )
    print(len(outcomes), len(coins), len(decision))


if __name__ == "__main__":
    main()
