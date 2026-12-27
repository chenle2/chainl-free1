from __future__ import annotations

import csv, sys, math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
import numpy as np
from sim.rate_fit import inventory
from weekday_drivers import friction
from rebound_estimator import (
    OUTPUT,
    POOLS,
    SOURCES,
    CACHE,
    TRAIN,
    MARKS,
    ROOT,
    OMIT,
    NAMES,
    TAGS,
    FEES,
    LABELS,
    load_models,
    periods,
    utc,
    timestamp,
    month_edges,
    normalized,
    RULE,
    write_csv,
)


def cash(market, phase, target):
    v = market.view
    p = v.panel
    start = market.initial + phase
    order, stride = target
    assert stride == 6
    totals, book = inventory(v, order, start, stride, 10000.0, 10000.0, FEES[0], 1, 0.005, 0.0025, 0.25)
    held = book[:, 2:]
    opening = np.vstack([np.zeros_like(held[:1]), held[:-1]])
    trade = held - opening
    current = p.open[start:]
    tick = np.broadcast_to(p.ticks, p.open.shape)[start:]
    price = opening * (current - p.close[start - 1 : -1]) + held * (p.close[start:] - current)
    carry = p.funding[start:] * opening
    liquidity = v.volume[start - 2 : -2]
    fees = friction(trade, current, tick, liquidity) + 0.002 * abs(trade) * current * (~v.live[start:])
    reserve = friction(held, p.close[start:], tick, liquidity)
    charge = fees + reserve - np.vstack([np.zeros_like(reserve[:1]), reserve[:-1]])
    net = price - carry - charge
    np.testing.assert_allclose(totals[0], net.sum(1), atol=1.0e-6, rtol=0)
    np.testing.assert_allclose([charge.sum(), carry.sum()], [totals[2], totals[3]], atol=1.0e-6, rtol=0)
    return np.stack([net, price, -carry, -charge, abs(trade) * current, held * current], axis=2)


def corr(x, y):
    a = x - x.mean()
    b = y - y.mean()
    ratio = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / ratio) if ratio > 1.0e-12 else np.nan


def ranks(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


def run(job):
    a, b, mode = job
    key = utc(a)[:7]
    original = mode == "standard" or key < "2026-01"
    src = POOLS if original else SOURCES
    cache = dict(CACHE)
    if not original:
        cache[2026] = TRAIN
    _, models = load_models((ROOT if original else OMIT) / "models", NAMES)
    market = next(periods(src, cache, models, a, b, MARKS if original else {}))
    p = market.view.panel
    with np.load(OUTPUT / mode / (key + ".npz"), allow_pickle=False) as saved:
        assert list(saved["symbols"]) == list(p.symbols) and int(saved["until"]) <= a - 86400
        extra = saved["pred"]
    evidence = []
    returns = []
    impact = []
    funding = p.funding.cumsum(0)
    for name in NAMES:
        ctrl = replace(market, models={name: dict(market.models[name], reinvest=False)})
        base = ctrl.alternative[name]
        for phase in range(6):
            first = market.initial + phase
            reference = ctrl.plan(name, phase, 1)
            control = cash(ctrl, phase, reference)
            returns.append([name, key, phase, TAGS[0], control[:, :, 0].sum()])
            for k, label in enumerate(TAGS[1:]):
                score = normalized(base.scores) + RULE["tilt"] * normalized(extra[k])
                unit = replace(ctrl, alternative={name: replace(base, scores=score)})
                target = unit.plan(name, phase, 1)
                current = cash(unit, phase, target)
                returns.append([name, key, phase, label, current[:, :, 0].sum()])
                diff = current - control
                for i, coin in enumerate(p.symbols):
                    total = diff[:, i].sum(0)
                    if not np.any(abs(total[:5]) > 1.0e-8):
                        continue
                    impact.append([name, phase, label, key, coin, *total[:5]])
                if name != NAMES[-1]:
                    continue
                for i in range(first, len(p.time) - 6, 6):
                    slot = i - 2
                    mask = market.view.live[i] & market.view.live[i + 6]
                    signal = extra[k, slot][mask]
                    settle = (p.open[i + 6] - p.open[i] - funding[i + 6] + funding[i]) / p.open[i]
                    realized = settle[mask]
                    original_weights = reference[0][slot]
                    difference = target[0][slot] - original_weights
                    selected = original_weights[mask] < -1.0e-6
                    directed = difference[mask]
                    ic = corr(ranks(signal), ranks(realized))
                    focus_ic = (
                        corr(ranks(signal[selected]), ranks(realized[selected]))
                        if selected.sum() >= 3
                        else None
                    )
                    changed = int(np.max(abs(difference)) > 1.0e-8)
                    strength = float(np.dot(directed, signal))
                    realized_edge = float(np.dot(directed, realized))
                    before = control[i - first : i - first + 6]
                    updated = current[i - first : i - first + 6]
                    values = (updated - before).sum((0, 1))
                    evidence.append(
                        [
                            label,
                            phase,
                            utc(p.time[i]),
                            ic,
                            focus_ic,
                            changed,
                            strength,
                            realized_edge,
                            *values[:5],
                        ]
                    )
    return impact, evidence, returns


def main(mode):
    folder = OUTPUT / mode
    assert mode in ("standard", "removed")
    with (folder / "monthly.csv").open(encoding="utf-8-sig") as f:
        check = {
            (r[1], r[0], int(r[2]), r[3]): float(r[8]) for r in list(csv.reader(f))[1:] if r[4] == LABELS[0]
        }
    jobs = [(a, b, mode) for a, b in month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(run, jobs))
    pieces, windows, books = [sum([v[j] for v in out], []) for j in (0, 1, 2)]
    assert len(check) == len(books) == 1296
    assert all(math.isclose(check[tuple(r[:4])], r[4], abs_tol=1.0e-6) for r in books)
    write_csv(
        folder / "contracts.csv",
        ["原策略", "起点", "候选", "月份", "合约", "净增量", "价格", "资金费", "交易费用", "成交额变化"],
        pieces,
    )
    write_csv(
        folder / "windows.csv",
        [
            "候选",
            "启动小时",
            "时点",
            "组内秩相关",
            "空头内秩相关",
            "改变目标",
            "预测同向",
            "理想权重增量",
            "六小时净增量",
            "价格",
            "资金费",
            "交易费用",
            "成交额变化",
        ],
        windows,
    )
    print(mode, len(windows), len(pieces), len(books))


if __name__ == "__main__":
    main(sys.argv[1])
