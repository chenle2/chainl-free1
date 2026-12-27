from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.signals import ema, volatility, changes
from sim.adaptive import normalized
from sim.net_rate import factors, signals
from weekday_check import sample_month, utc, timestamp, month_edges, write_csv, FOLDER, RULE, FEES, LABELS
from weekday_protection import CHOICES, execute
from deferral import shift

RANKS = (2, 3, 4, 5, 6)
LOOK = (168, 336, 504, 672)


def templates(market):
    scores = factors(market.view.panel)
    p = market.view.panel
    price = np.log(p.close)
    vol = volatility(changes(price, 1), 144)
    for horizon in LOOK:
        if ("momentum_carry", horizon) not in scores:
            scores["momentum_carry", horizon] = changes(price, horizon) / (
                vol * np.sqrt(horizon)
            ) + 0.35 * normalized(ema(-p.funding / p.open, horizon))
        for count in RANKS:
            rule = dict(RULE, lookback=horizon, k=count)
            yield horizon, count, signals(scores, rule)


def measure(bounds):
    tag, mo, original = sample_month(bounds)
    rows = []
    for look, k, matrix in templates(mo):
        if look == 336 and k == 2:
            np.testing.assert_array_equal(original, matrix)
        for phase in range(48):
            first = mo.initial + phase
            t = mo.view.panel.time[first::48]
            weak = CHOICES[tag, phase][1]
            week = (t // 86400 + 3) % 7
            for label, skip in (("按期", np.zeros(len(week), bool)), ("避开弱日", week == weak)):
                skip[0] = False
                for lag in (1, 2):
                    desired, schedule = shift(matrix, first, lag, 48, skip, None)
                    for j in (0, 1) if lag == 1 else (2,):
                        result, path, _ = execute(
                            mo, desired, first, lag, schedule, 10000.0, FEES[j], 10000.0
                        )
                        rows.append([tag, phase, look, k, label, LABELS[j], len(path), *result.tolist()])
    print(tag, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    calendar = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(measure, calendar), [])
    write_csv(
        FOLDER / "holdings.csv",
        [
            "月",
            "时点",
            "回看",
            "单边数量",
            "处理",
            "情景",
            "小时",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "敞口",
            "耗尽",
            "最低不利净值",
            "负收益",
            "正收益",
        ],
        rows,
    )
    print(len(rows), sum(row[13] >= 0 for row in rows))
