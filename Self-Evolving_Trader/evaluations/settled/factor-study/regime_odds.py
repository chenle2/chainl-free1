from __future__ import annotations

import hashlib
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from sim.group_ledger import read
from sim.market_state import STATES
from sim.rate_audit import write_csv
from time_panel import HERE, SHOCKS, STUDY

MANIFEST = read(HERE / "manifest.json")
OUT = STUDY / "classification"
TAGS = ["历史比例", "延续当前", "状态转换", "量价回归", "量价与持仓回归"]


@lru_cache(maxsize=18)
def market(name):
    source = HERE / name
    if hashlib.sha256(source.read_bytes()).hexdigest() != MANIFEST[name]:
        raise ValueError("行情文件版本不匹配")
    with np.load(source, allow_pickle=False) as data:
        keys = (
            "states",
            "clock",
            "truth",
            "x",
            "x_late",
            "later",
            "labels",
            "signal_time",
            "names",
            "horizons",
            "original",
        )
        values = {key: data[key] for key in keys}
        assert np.all(data["signal_time"] == data["clock"] - 3600)
        assert tuple(values["horizons"]) == SHOCKS
    return values


def estimator(x, y, now, weights, penalty):
    weighted = weights / weights.sum()
    mu = weighted @ x
    odds = weighted @ y
    scale = np.sqrt(weighted @ ((x - mu) ** 2))
    scale = np.where(scale < 1.0e-8, 1.0, scale)
    z = np.clip((x - mu) / scale, -4.0, 4.0)
    z0 = np.clip((now - mu) / scale, -4.0, 4.0)
    m = z * weighted[:, None]
    reg = z.T @ m + np.eye(z.shape[1]) * penalty
    beta = np.linalg.solve(reg, m.T @ (y - odds))
    return z0 @ beta + odds


def normalized(p):
    z = np.maximum(0.005, p)
    return z / z.sum(1, keepdims=True)


def classify(train, vals, cur, query, y, w):
    base = w @ y / w.sum()
    unconditional = np.broadcast_to(base, (len(vals), 6))
    mark = 0.6 * np.eye(6)[query] + 0.4 * unconditional
    joint = np.eye(6)[cur].T @ (y * w[:, None])
    next_state = normalized(joint + base * 168)
    yield unconditional
    yield mark
    yield next_state[query]
    for feature in (25, train.shape[1]):
        yield normalized(estimator(train[:, :feature], y, vals[:, :feature], w, 0.75))


def accuracy(p, truth):
    best = p.argmax(1)
    success = (best == truth).mean()
    cross = -np.log(np.maximum(p[np.arange(len(p)), truth], 1.0e-9)).mean()
    brier = ((p - np.eye(6)[truth]) ** 2).sum(1).mean()
    directional = (best % 3 == truth % 3).mean()
    risk = (best // 3 == truth // 3).mean()
    hits = np.bincount(truth[best == truth], minlength=6)
    total = np.bincount(truth, minlength=6)
    present = total > 0
    return [len(best), success, cross, brier, directional, risk, np.mean(hits[present] / total[present])]


def folds(group):
    items = sorted(k for k in MANIFEST if k.endswith("-" + group + ".npz"))
    from_at = 4 if group == "price" else 12
    for i, target in enumerate(items):
        if i < from_at:
            continue
        earlier = items[max(0, i - 12) : i]
        yield (group, earlier, target)


def load_train(earlier, target):
    past = [market(k) for k in earlier]
    current = market(target)
    for item in past:
        assert np.array_equal(item["names"], current["names"]) and np.array_equal(
            item["labels"], current["labels"]
        )
    history = {k: np.concatenate([v[k] for v in past], axis=0) for k in ("clock", "x", "states", "truth")}
    assert np.all(np.diff(history["clock"]) == 3600)
    return past, current, history


def compute(task):
    group, earlier, target = task
    past, cur, train = load_train(earlier, target)
    start = cur["clock"][0]
    rows = []
    probabilities = {}
    for j, h in enumerate(SHOCKS):
        train_clock = train["clock"]
        use = (train_clock + (h + 24) * 3600 <= start) & (train["truth"][:, j] >= 0)
        assert train_clock[use].max() + h * 3600 < cur["signal_time"].min()
        w = 2 ** (-(start - train_clock[use]) / (86400 * 180))
        truth = cur["truth"][:, j]
        known = truth >= 0
        y = np.eye(6)[train["truth"][use, j]]
        for tier, inputs in (("正常", ("x", "states")), ("信息滞后", ("x_late", "later"))):
            estimates = list(
                classify(train["x"][use], cur[inputs[0]], train["states"][use], cur[inputs[1]], y, w)
            )
            probabilities[f"p{j}" + ("a" if tier == "正常" else "b")] = np.stack(estimates)
            for tag, p in zip(TAGS, estimates):
                rows.append([group, target[:7], h, tier, tag, *accuracy(p[known], truth[known])])
    folder = OUT / target
    with folder.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream, **probabilities, truth=cur["truth"], time=cur["clock"], labels=STATES, tags=TAGS
        )
    folder.with_suffix(".part").replace(folder)
    return rows


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    tasks = list(folds("price")) + list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(compute, tasks, chunksize=6), [])
    write_csv(
        OUT / "scores.csv",
        [
            "市场组",
            "月份",
            "预测时长",
            "输入条件",
            "方法",
            "可核对时点",
            "六类准确率",
            "交叉熵",
            "布里尔分数",
            "方向三类准确率",
            "波动率两类准确率",
            "月内平均召回率",
        ],
        rows,
    )
    for group in ("price", "liquid"):
        for h in SHOCKS:
            values = []
            for tag in TAGS:
                data = np.array(
                    [q[5:] for q in rows if q[0] == group and q[2] == h and q[3] == "正常" and q[4] == tag]
                )
                values.append(np.average(data[:, [1, 3]], axis=0, weights=data[:, 0]).round(4).tolist())
            print(group, h, values, flush=True)


if __name__ == "__main__":
    main()
