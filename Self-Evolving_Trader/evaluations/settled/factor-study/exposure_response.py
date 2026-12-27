from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from weekday_check import sample_month, utc, timestamp, month_edges, write_csv, FOLDER, FEES, LABELS, RULE
from weekday_protection import CHOICES, execute
from deferral import shift
from sim.adaptive import indicators
from sim.signals import changes, volatility
from sim.net_rate import weights


def build(month):
    p = month.view.panel
    score = indicators(p)[RULE["factor"], RULE["lookback"]]
    price = np.log(p.close)
    returns = changes(price, 1)
    risk = volatility(returns, 168)
    relative = risk / np.maximum(np.median(risk, axis=1, keepdims=True), 1.0e-6)
    daily = abs(changes(price, 24))
    short = volatility(returns, 12) / np.maximum(risk, 1.0e-6)
    scores = {}
    for side in (1, -1):
        order = side * weights(score, 1, "both", 2)
        selected = order > 0.1
        relative_top = np.max(relative * selected, axis=1)
        absolute_top = np.max(risk * selected, axis=1)
        trend = np.max(daily * selected, axis=1)
        recent = np.max(short * selected, axis=1)
        raw = np.sort(score * side, axis=1)
        margin = raw[:, -2] - raw[:, -3]
        scores[side] = dict(
            相对波动两倍=relative_top > 2.0,
            相对波动三倍=relative_top > 3.0,
            小时波动百分之二=absolute_top > 0.02,
            小时波动百分之三=absolute_top > 0.03,
            单日涨跌超两成=trend > np.log(1.2),
            单日涨跌超四成=trend > np.log(1.4),
            近期波动两倍=recent > 2.0,
            排名接近=margin < 0.15,
            波动和排名同时异常=(margin < 0.15) & (relative_top > 2.0),
        )
    base = weights(score, 1, "both", 2)
    yield "原策略", "原规则", base
    for group in (3, 4):
        spread = weights(score, 1, "both", group)
        for tag in scores[1]:
            shift_long = scores[1][tag][:, None]
            shift_short = scores[-1][tag][:, None]
            plus = np.where(shift_long, np.maximum(spread, 0.0), np.maximum(base, 0.0))
            minus = np.where(shift_short, np.minimum(spread, 0.0), np.minimum(base, 0.0))
            yield tag, "仅分散异常侧至" + str(group), plus + minus
            if group != 3:
                continue
            yield (
                tag,
                "保留异常侧一半仓位",
                np.where(shift_long, np.maximum(base, 0.0) * 0.5, np.maximum(base, 0.0))
                + np.where(shift_short, np.minimum(base, 0.0) * 0.5, np.minimum(base, 0.0)),
            )


def evaluate(task):
    tag, market, original = sample_month(task)
    out = []
    choices = {(a, b): w for a, b, w in build(market)}
    np.testing.assert_array_equal(choices["原策略", "原规则"], original)
    for phase in range(48):
        start = market.initial + phase
        grid = market.view.panel.time[start::48]
        skip = (grid // 86400 + 3) % 7 == CHOICES[tag, phase][1]
        skip[0] = False
        for (trial, method), raw in choices.items():
            for delay in (1, 2):
                target, active = shift(raw, start, delay, 48, skip, None)
                points = np.arange(start - 1 - delay, len(raw) - 1 - delay, 48)
                delta = np.max(abs(raw[points] - original[points]), axis=1)
                used = np.sum((delta > 1.0e-7) & ~skip)
                for tier in (0, 1) if delay == 1 else (2,):
                    result, path, _ = execute(
                        market, target, start, delay, active, 10000.0, FEES[tier], 10000.0
                    )
                    out.append([tag, phase, trial, method, LABELS[tier], len(path), used, *result.tolist()])
    print(tag, len(out), flush=True)
    return out


if __name__ == "__main__":
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=9, mp_context=get_context("spawn")) as pool:
        data = sum(pool.map(evaluate, dates), [])
    write_csv(
        FOLDER / "conditional-breadth.csv",
        [
            "月",
            "相位",
            "条件",
            "方式",
            "情景",
            "小时",
            "生效数",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "成交",
            "敞口",
            "耗尽",
            "不利净值",
            "负收益",
            "正收益",
        ],
        data,
    )
    print(len(data), sum(row[13] >= 0 for row in data), flush=True)
