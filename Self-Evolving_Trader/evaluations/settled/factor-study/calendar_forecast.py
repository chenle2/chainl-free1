from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from iteration_study import STUDY, profiles, utc
from sim.strategy_replay import PRICE
from sim.regime_replay import load_sample
from sim.rate_audit import write_csv
from iteration_walk import checked

FOLDER = STUDY / "classification"
TESTS = ("常规", "成本增加", "信息晚到")
FACTOR = ("按整点", "按资金费时钟", "按星期", "按时段残差")


def sample(uid):
    model = profiles()[uid]
    price = model.group == PRICE
    directory = STUDY / ("rolling-recheck/blocks" if price else "frozen")
    for file in sorted(directory.glob("*/" + uid + ".npz")):
        s = load_sample(file) if price else checked(file)
        assert s.version == model.version
        dates = np.arange(s.start, s.end, 3600)
        index = np.searchsorted(s.clock, dates, side="right") - 1
        due = s.clock[np.maximum(index, 0)] == dates
        state = s.states[np.maximum(index, 0)]
        state[index < 0] = -1
        calendar = np.column_stack(
            [dates // 3600 % 24, dates // 3600 % 8, (dates // 86400 + 3) % 7, state, 1 * due, dates]
        )
        yield calendar, s.reference.T


def predict(history, query):
    stamps = np.vstack([v[0] for v in history])[:-24]
    outcomes = np.vstack([v[1] for v in history])[:-24]
    assert stamps[-1, -1] + 25 * 3600 <= query[0, -1]
    y = np.mean(outcomes * np.array([[1.8, 0.6, 0.6]]), axis=1)
    prior = stamps[:, 3] * 2 + stamps[:, 4]
    valid = prior >= 0
    assigned = prior[valid]
    center = np.bincount(assigned, weights=y[valid], minlength=12) / np.maximum(
        np.bincount(assigned, minlength=12), 1
    )
    residual = y.copy()
    residual[valid] -= center[assigned]
    for tag, field, signal, size in zip(FACTOR, [0, 1, 2, 0], [y, y, y, residual], [24, 8, 7, 24]):
        hours = stamps[:, field]
        count = np.bincount(hours, minlength=size)
        mean = np.bincount(hours, weights=signal, minlength=size) / np.maximum(count, 1)
        rate = mean - signal.mean()
        weak = np.argsort(rate, kind="stable")[: max(1, size // 4)]
        strong = np.argsort(-rate, kind="stable")[: max(1, size // 4)]
        yield tag, np.isin(query[:, field], weak), np.isin(query[:, field], strong), weak, strong


def evaluate(name):
    parts = list(sample(name))
    warm = 4 if profiles()[name].group == PRICE else 12
    statistics = []
    review = []
    for i in range(warm, len(parts)):
        clock, y = parts[i]
        for method, low, high, weak, strong in predict(parts[max(0, i - 12) : i], clock):
            label = utc(clock[0, -1])[:7]
            assert not np.any(low & high)
            for j, stage in enumerate(TESTS):
                result = y[:, j]
                statistics.append(
                    [
                        name,
                        label,
                        method,
                        stage,
                        len(low),
                        int(low.sum()),
                        int(high.sum()),
                        result.sum(),
                        result[low].sum(),
                        result[high].sum(),
                        int((result[low] < 0).sum()),
                        int((result[high] < 0).sum()),
                    ]
                )
            review.append([name, label, method, " ".join(map(str, weak)), " ".join(map(str, strong))])
    return statistics, review


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(evaluate, sorted(profiles())))
    labels = [
        "账户",
        "月份",
        "评估因素",
        "情景",
        "全部小时",
        "预测偏弱小时",
        "预测偏强小时",
        "总净额",
        "偏弱时段净额",
        "偏强时段净额",
        "偏弱组亏损小时",
        "偏强组亏损小时",
    ]
    rows = sum((v[0] for v in results), [])
    write_csv(FOLDER / "calendar-forecast.csv", labels, rows)
    write_csv(
        FOLDER / "calendar-select.csv",
        ["账户", "月份", "评估因素", "预测较弱 UTC", "预测较强 UTC"],
        sum((v[1] for v in results), []),
    )
    print(len(results), len(rows), flush=True)
