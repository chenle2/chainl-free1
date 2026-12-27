from __future__ import annotations

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from regime_odds import folds, load_train, OUT, estimator
from sim.rate_audit import write_csv
from sim.regime_learning import summarize

METHODS = ("历史均值", "历史与风险", "六类状态", "量价条件", "量价与持仓", "混合估计")
CONDITIONS = ("正常", "成本提高", "信息滞后")


def gains(earnings, time, h):
    base = np.r_[np.zeros((1, earnings.shape[1])), np.cumsum(earnings, axis=0)]
    label = np.arange(0, len(time) - h + 1)
    assert earnings.shape[0] == len(time)
    return label, (base[label + h] - base[label]) / h


def relative_scores(train, earning, cur, schedule, h):
    cutoff = cur["clock"][0]
    indices, goal = gains(earning, train["clock"], h)
    valid = train["clock"][indices] + (h + 24) * 3600 <= cutoff
    indices = indices[valid]
    goal = goal[valid]
    past = train["clock"][indices]
    lags = train["states"][indices]
    weights = 2.0 ** (-(cutoff - past) / (86400 * 180))
    gain, error, _ = summarize(goal, np.ones(len(goal)), past // 604800, weights)
    adjusted = gain - 0.65 * error
    states = []
    for k in range(6):
        subset = lags == k
        if subset.sum() < 24:
            states.append(adjusted)
            continue
        bonus, spread, _ = summarize(
            goal[subset], np.ones(subset.sum()), past[subset] // 604800, weights[subset]
        )
        share = subset.sum() / (subset.sum() + 2160.0)
        states.append(adjusted * (1.0 - share) + share * (bonus - 0.65 * spread))
    local = np.stack(states)
    matrix = train["x"][indices]
    for x, labels in ((cur["x"], cur["states"]), (cur["x_late"], cur["later"])):
        shape = (len(schedule), len(gain))
        yield (
            np.broadcast_to(gain, shape),
            np.broadcast_to(adjusted, shape),
            local[labels[schedule]],
            *[
                estimator(matrix[:, :k], goal, x[schedule, :k], weights, 1.0) - 0.65 * error
                for k in (25, matrix.shape[1])
            ],
        )


def run(task):
    group, earlier, target = task
    past, cur, train = load_train(earlier, target)
    old = np.concatenate([w["original"][0] for w in past])
    outcome = []
    for h in (1, 6, 24):
        ix, _ = gains(cur["original"][0], cur["clock"], h)
        lines = list(relative_scores(train, old, cur, ix, h))
        for condition, title in enumerate(CONDITIONS):
            results = gains(cur["original"][condition], cur["clock"], h)[1]
            scores = lines[int(condition == 2)]
            combination = 0.4 * scores[1] + 0.25 * scores[2] + 0.35 * scores[3]
            for method, est in zip(METHODS, (*scores, combination)):
                order = np.argsort(-est, axis=1, kind="stable")
                ranked = np.take_along_axis(results, order, axis=1)
                all_value = ranked.mean(1)
                top = ranked[:, 0]
                head = ranked[:, :5].mean(1)
                bottom = ranked[:, -5:].mean(1)
                changes = 1.0 - (order[h:, None, :5] == order[:-h, :5, None]).any(axis=2).mean(axis=1)
                outcome.append(
                    [
                        group,
                        target[:7],
                        h,
                        title,
                        method,
                        len(top),
                        top.mean(),
                        head.mean(),
                        all_value.mean(),
                        (top - all_value).mean(),
                        (head - all_value).mean(),
                        (head - bottom).mean(),
                        (head > all_value).mean(),
                        changes.mean(),
                    ]
                )
    return outcome


def main():
    tasks = list(folds("price")) + list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(run, tasks, chunksize=6), [])
    write_csv(
        OUT / "ordering.csv",
        [
            "组别",
            "月份",
            "时长",
            "成本和信息",
            "筛选方法",
            "评估起点",
            "首位",
            "前五均值",
            "全体均值",
            "首位相对全体",
            "前五相对全体",
            "前五减后五",
            "前五超过全体频率",
            "间隔一个预测周期后的前五替换率",
        ],
        rows,
    )
    for group in ("price", "liquid"):
        for h in (1, 6, 24):
            values = []
            for method in METHODS:
                q = np.array(
                    [v[5:] for v in rows if v[0] == group and v[2] == h and v[3] == "正常" and v[4] == method]
                )
                values.append(np.average(q[:, [5, 8]], axis=0, weights=q[:, 0]).round(4).tolist())
            print(group, h, values, flush=True)


if __name__ == "__main__":
    main()
