from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.holdings_overlap import select_five, aggregate
from sim.rate_audit import write_csv
from sim.regime_replay import risk_metrics
from sim.strategy_replay import PathResult
from allocate_period import (
    HERE,
    OUT,
    folds,
    load_train,
    relative_scores,
    TradingMonth,
    CONDITIONS,
    FRICTION,
    POOLS,
    MARKS,
    minute_path,
    sample,
)


def classify(holds, pred):
    mixed = 0.4 * pred[1] + 0.25 * pred[2] + 0.35 * pred[3]
    for label, score in (("混合", mixed), ("状态", pred[2]), ("长期", pred[1])):
        for pressure in (0.0, 0.5, 1.0, 2.0):
            selection, common, replaced = select_five(holds, score, 8 / 6, pressure)
            policies = [("等分", 0.25, False)]
            if label == "混合" and pressure in (0.0, 1.0):
                policies.extend(
                    [
                        ("单币上限15%", 0.15, False),
                        ("同侧分散15%", 0.15, True),
                        ("单币上限10%", 0.1, False),
                        ("同侧分散10%", 0.1, True),
                    ]
                )
            for method, cap, redistribute in policies:
                weight = aggregate(holds, selection, cap, redistribute)
                yield (
                    label,
                    pressure,
                    method,
                    weight,
                    common.mean(),
                    replaced.sum(),
                    np.max(abs(weight), axis=1).mean(),
                )


def run(task):
    group, earlier, target = task
    past, now, train = load_train(earlier, target)
    historic = np.concatenate([v["original"][0] for v in past])
    with np.load(HERE / target) as file:
        alpha = file["instant"], file["delayed"]
        a, b = int(file["start"]), int(file["end"])
        symbols = tuple(file["instruments"])
    view, first = sample(POOLS[int(target[:4])], "20", a, b)
    assert symbols == view.panel.symbols
    stress = {
        day: minute_path(folder, view.panel, day, day + 86400)
        for day, folder in MARKS.items()
        if a <= day < b
    }
    model = dict(capital=10000.0, threshold=0.005, reinvest=False)
    month = TradingMonth(a, b, view, first, {"mix": model}, {}, None, {}, {}, {}, stress)
    hours = (b - a) // 3600
    candidates = list(relative_scores(train, historic, now, np.arange(hours), 6))
    data = []
    for late, matrix in enumerate(alpha):
        for phase in range(6):
            clocks = np.arange(phase, hours, 6)
            values = matrix[clocks]
            pred = [entry[clocks] for entry in candidates[late]]
            for method, coefficient, policy, order, shared, changes, ceiling in classify(values, pred):
                raw = np.zeros_like(view.panel.close)
                raw[first + clocks - 2 - late] = order
                for j in (0, 1) if not late else (2,):
                    pnl, stats, low, bad = month.settle(
                        "mix", phase, late + 1, FRICTION[j], 10000.0, (raw, 6)
                    )
                    row = risk_metrics(
                        PathResult(pnl, stats[2], stats[3], stats[4], stats[7], bad, low), 10000.0
                    )
                    data.append(
                        [
                            target[:7],
                            phase,
                            CONDITIONS[j],
                            method,
                            coefficient,
                            policy,
                            hours,
                            *row.tolist(),
                            shared,
                            changes,
                            ceiling,
                        ]
                    )
    print(target, len(data), flush=True)
    return data


def main():
    tasks = list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(run, tasks, chunksize=4), [])
    write_csv(
        OUT / "overlap.csv",
        [
            "月份",
            "启动小时",
            "情景",
            "策略排序",
            "重叠惩罚",
            "仓位约束",
            "时长",
            "净收益",
            "最大回撤",
            "费用",
            "资金费",
            "成交数",
            "持仓均值",
            "净值耗尽",
            "不利估值最低",
            "亏损合计",
            "盈利合计",
            "平均重叠",
            "替换次数",
            "最大单币占比均值",
        ],
        rows,
    )
    print(len(rows), sum(x[13] >= 0 for x in rows))


if __name__ == "__main__":
    main()
