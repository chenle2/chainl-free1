from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from sim.signals import changes, volatility, ema
from sim.net_rate import weights, factors
from sim.adaptive import normalized
from sim.position_signals import load
from participants import relative
from assemble import ARCHIVE, align, apply_patches
from weekday_check import sample_month, FOLDER, utc, timestamp, month_edges, FEES, LABELS, write_csv
from weekday_protection import execute, CHOICES
from deferral import shift


def inputs(view, opening):
    p = view.panel
    stock = load(ARCHIVE, p)
    ref = align(p, opening)
    apply_patches(p, ref)
    oi, value, top, big, people, takers = np.moveaxis(stock.entries, 2, 0)
    premium = np.log(p.close / np.where(ref > 0, ref, np.nan))
    rates = p.funding / p.open
    price = np.log(p.close)
    fund = normalized(ema(-rates, 336))
    risk = volatility(changes(price, 1), 144)
    strength = changes(price, 336) / (risk * np.sqrt(336))
    score = strength + fund * 0.35
    check = factors(p)["momentum_carry", 336]
    np.testing.assert_allclose(score, check, atol=1.0e-9)
    flow = (2.0 * p.buy - p.volume) / np.maximum(p.volume, 1.0e-6)
    impulse = changes(price, 24) / (risk * np.sqrt(24))
    location = np.sign(score) * np.maximum(abs(impulse) - 1.5, 0.0)
    components = [
        ("大户相对全体", big - people),
        ("全体账户反向", -people),
        ("持仓差异变化", changes(big - people, 24)),
        ("大户账户相对全体", top - people),
        ("逆向日动量", -impulse),
        ("短时主动成交", ema(flow, 6)),
        ("长时主动成交", ema(flow, 72)),
        ("持仓量和价格", changes(oi, 24) * impulse),
        ("持仓量逆向", -changes(oi, 24)),
        ("指数溢价逆向", -premium),
        ("短期资金费", ema(-rates, 24)),
        ("过度波动", -location),
        ("流动性支持", ema(np.log1p(p.close * p.volume), 72) * np.sign(score)),
    ]
    yield "固定规则", 1.0, score
    yield "移除资金费", 0.0, strength
    yield "资金费加倍", 0.70, strength + fund * 0.7
    for label, raw in components:
        z = np.clip(relative(raw, view.live), -3.0, 3.0)
        for size in (0.25, 0.5):
            adjusted = score + size * z
            if not np.isfinite(adjusted).all():
                raise ValueError("外部指标缺失时回退失败")
            yield label, size, adjusted


def sweep(bounds):
    key, market, original = sample_month(bounds)
    cases = []
    for label, value, raw in inputs(market.view, market.initial):
        order = weights(raw, 1, "both", 2)
        if label == "固定规则":
            np.testing.assert_array_equal(order, original)
        else:
            assert len(raw) == len(original)
        for phase in range(48):
            first = market.initial + phase
            grid = market.view.panel.time[first::48]
            days = (grid // 86400 + 3) % 7
            avoid = days == CHOICES[key, phase][1]
            avoid[0] = False
            for mode, skip in (("按期", np.zeros(len(grid), bool)), ("弱日不换仓", avoid)):
                for lag in (1, 2):
                    selected, active = shift(order, first, lag, 48, skip, None)
                    pos = np.arange(first - 1 - lag, len(order) - 1 - lag, 48)
                    count = int(np.sum((np.abs(original[pos] - order[pos]).sum(1) > 1.0e-7) & ~skip))
                    for j in (0, 1) if lag == 1 else (2,):
                        metrics, result, _ = execute(
                            market, selected, first, lag, active, 10000.0, FEES[j], 10000.0
                        )
                        cases.append(
                            [key, phase, mode, label, value, LABELS[j], len(result), count, *metrics.tolist()]
                        )
    print(key, len(cases), flush=True)
    return cases


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        data = sum(pool.map(sweep, month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))), [])
    write_csv(
        FOLDER / "trader-features.csv",
        [
            "月",
            "相位",
            "调仓",
            "特征",
            "强度",
            "情景",
            "时长",
            "差异次数",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "交易笔数",
            "持仓",
            "耗尽",
            "最差不利估值",
            "亏损",
            "盈利",
        ],
        data,
    )
    print(len(data), sum(row[14] >= 0 for row in data))
