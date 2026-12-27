from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.engine import ExecutionCosts
from sim.rate_fit import sample
from sim.rate_audit import write_csv
from sim.validate_accounts import TradingMonth
from sim.mark_risk import minute_path
from sim.regime_replay import risk_metrics
from sim.strategy_replay import PathResult

from iteration_study import POOLS, MARKS
from regime_odds import load_train, folds, HERE, OUT
from state_selection import CONDITIONS, relative_scores, METHODS

FIXED = ("所有策略等分", "岭回归空头", "动量入选复核")
MEMBERS = ("aligned.ridge-short", "confirmation.confirm-adaptive-6h-direction-first-selloff-momentum")
CADENCE = (6, 24)
HISTORY = (6, 24)
FRICTION = (ExecutionCosts(4.0, 1.0, 5.0), ExecutionCosts(10.0, 3.0, 5.0), ExecutionCosts(4.0, 1.0, 5.0))


def choices(names, rows, weights, scoring, period):
    yield FIXED[0], weights[rows].mean(1), 0
    for key, label in zip(MEMBERS, FIXED[1:]):
        yield label, weights[rows, names.index(key)], 0
    full = (*scoring, 0.40 * scoring[1] + 0.25 * scoring[2] + 0.35 * scoring[3])
    for label, values in zip(METHODS, full):
        scores = values[rows]
        if not np.isfinite(scores).all():
            raise ValueError("策略适配评分无效")
        order = np.argsort(-scores, axis=1, kind="stable")
        selected = order[:, :5]
        combined = weights[rows[:, None], selected].mean(1)
        replacements = (~(selected[1:, :, None] == selected[:-1, None, :]).any(axis=2)).sum()
        yield label, combined, int(replacements)
        if label not in ("量价条件", "量价与持仓", "混合估计"):
            continue
        pick = np.zeros_like(selected)
        pick[0] = selected[0]
        penalty = 8.0 / period
        for i in range(1, len(rows)):
            shifted = scores[i].copy()
            shifted[pick[i - 1]] += penalty
            pick[i] = np.argsort(-shifted, kind="stable")[:5]
        changes = (~(pick[1:, :, None] == pick[:-1, None, :]).any(axis=2)).sum()
        buffered = weights[rows[:, None], pick].mean(1)
        yield label + "并限制轮换", buffered, int(changes)


def simulate(task):
    group, early, target = task
    historical, now, history = load_train(early, target)
    realized = np.concatenate([w["original"][0] for w in historical])
    with np.load(HERE / target, allow_pickle=False) as panel:
        names = panel["names"].tolist()
        holdings = panel["instant"], panel["delayed"]
        a, b = int(panel["start"]), int(panel["end"])
        instruments = tuple(panel["instruments"])
        assert panel["signal_time"].max() < b
    view, first = sample(POOLS[int(target[:4])], "20", a, b)
    assert instruments == view.panel.symbols
    stress = {
        date: minute_path(path, view.panel, date, date + 86400)
        for date, path in MARKS.items()
        if a <= date < b
    }
    models = {"allocation": dict(capital=10000.0, threshold=0.005, reinvest=False)}
    mo = TradingMonth(a, b, view, first, models, {}, None, {}, {}, {}, stress)
    output = []
    hours = (b - a) // 3600
    for h in HISTORY:
        point = np.arange(hours)
        trained = list(relative_scores(history, realized, now, point, h))
        for stride in CADENCE:
            if h == 6 and stride == 24:
                continue
            for phase in range(6):
                rows = np.arange(phase, hours, stride)
                for tier, title in enumerate(CONDITIONS):
                    lag = int(tier == 2)
                    raw = holdings[lag]
                    slots = rows + first - 2 - lag
                    template = np.zeros_like(view.panel.close)
                    for name, prediction, switches in choices(names, rows, raw, trained[lag], h):
                        if np.max(np.sum(abs(prediction), axis=1)) > 1.00001:
                            raise ValueError("组合敞口超限")
                        template[slots] = prediction
                        diff, stats, adverse, bad = mo.settle(
                            "allocation", phase, 1 + lag, FRICTION[tier], 10000.0, (template, stride)
                        )
                        summary = risk_metrics(
                            PathResult(diff, stats[2], stats[3], stats[4], stats[7], bad, adverse), 10000.0
                        )
                        output.append(
                            [
                                target[:7],
                                h,
                                stride,
                                phase,
                                title,
                                name,
                                hours,
                                *summary.tolist(),
                                switches,
                                np.std(diff),
                                np.max(diff),
                                np.min(diff),
                            ]
                        )
    print(target, len(output), flush=True)
    return output


def main():
    tasks = list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(simulate, tasks, chunksize=3), [])
    write_csv(
        OUT / "dispatch.csv",
        [
            "月份",
            "预测时长",
            "调仓间隔",
            "启动小时",
            "场景",
            "规则",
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
            "策略替换次数",
            "小时标准差",
            "最好一小时",
            "最差一小时",
        ],
        rows,
    )
    print(len(rows), sum(row[13] >= 0 for row in rows))


if __name__ == "__main__":
    main()
