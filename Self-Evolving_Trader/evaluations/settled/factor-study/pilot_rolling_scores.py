from __future__ import annotations

import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_matched_context import market
from pilot_single_opportunity import OUTPUT as SINGLE
from pressure_audit import CASES, HOME

from sim.context_library import interval
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.rolling_scores import (
    feature_map,
    folds,
    infer,
    objectives,
    orientation,
    parameters,
    summary,
)

OUTPUT = HOME / "rolling-opportunity-238"
PLAN = OUTPUT.with_suffix(".json")
KEY = "fc3131919c7844af67f8db407ce9d89da221e047e247475ef3f6766c32fcdcea"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/rolling_scores.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


TAPE = {}
STATS = {}
FACTORS = {}
WEIGHTS = {}
CLOCK = []


@lru_cache(None)
def payoffs(e, lev, y, a):
    key = f"labels/{e}-{lev}-{y}-{a}.npz"
    require(digest(SINGLE / key) == read(SINGLE / "proof.json")["labels"][key], "训练收益凭据不匹配")
    with np.load(SINGLE / key, allow_pickle=False) as z:
        return z["values"], z["status"]


def history(alt, leverage):
    keys = (*CASES[:3], (2026, alt))
    series = market(alt, "clock")
    keep = interval(series, SPEC["时区"])
    y = [
        np.stack([np.concatenate([payoffs(e, leverage, k, a)[q] for k, a in keys])[keep] for e in (0, 1)])
        for q in (0, 1)
    ]
    return series[keep], *y


def initialize():
    for alt in (0, 1):
        clock = market(alt, "clock")
        indices = interval(clock, SPEC["时区"])
        if not alt:
            CLOCK.extend(clock[indices].tolist())
        np.testing.assert_array_equal(CLOCK, clock[indices])
        src = market(alt, "x")[indices]
        active = market(alt, "safe")[indices]
        n = len(CLOCK)
        FACTORS[alt] = src.reshape(n, 40, src.shape[-1])
        TAPE[alt] = active.reshape(n, 40)
    time_, net, state = history(0, 2)
    np.testing.assert_array_equal(CLOCK, time_)
    mask = TAPE[0]
    y = np.zeros((*mask.shape, 12))
    y[mask] = objectives(
        net.reshape(2, n, 40, 3)[:, mask], state.reshape(2, n, 40, 3)[:, mask], SPEC["阈值"], SPEC["惩罚"]
    )
    STATS["y"] = y
    return folds(time_, SPEC)


def vector(alt, a, b):
    return feature_map(FACTORS[alt][a:b], *STATS["scales"])


def segment(pair):
    a, b = pair
    return pair, summary(vector(0, a, b), STATS["y"][a:b], TAPE[0][a:b])


def month(job):
    alt, i, j = job
    x = vector(alt, i, j)
    y = infer(x, WEIGHTS[i], FACTORS[alt][i:j, :, 1])
    y[~TAPE[alt][i:j]] = np.nan
    require(np.isfinite(y[TAPE[alt][i:j]]).all(), "预测结果包含无效值")
    return alt, i, j, y


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    windows = initialize()
    require(len(windows) == 36, "测试月份数错误")
    cutoff = windows[0][1]
    STATS["scales"] = orientation(FACTORS[0][:cutoff], TAPE[0][:cutoff], SPEC["估计约束"])
    splits = np.unique([k for a, b, _, _ in windows for k in (a, b)])
    blocks = list(itertools.pairwise(splits))
    ready = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        cache = dict(pool.map(segment, blocks))
    learned = []
    for a, b, i, j in windows:
        section = [v for (left, right), v in cache.items() if left >= a and right <= b]
        gram, target, n, records = map(sum, zip(*section, strict=True))
        require(n == int(TAPE[0][a:b].any(1).sum()) and records == int(TAPE[0][a:b].sum()), "归并统计量漏算")
        beta = parameters(gram, target, n, SPEC["正则化"])
        WEIGHTS[i] = beta
        learned.append([CLOCK[a], CLOCK[b - 1] + 3600, CLOCK[i], CLOCK[j - 1] + 3600, records, n])
    for idx in (0, 17, 35):
        a, b, i, j = windows[idx]
        g, h, n, _ = summary(vector(0, a, b), STATS["y"][a:b], TAPE[0][a:b])
        np.testing.assert_allclose(parameters(g, h, n, SPEC["正则化"]), WEIGHTS[i], rtol=1e-8, atol=1e-9)
        before = month((0, i, i + 1))[3]
        np.testing.assert_allclose(before, month((0, i, j))[3][:1], equal_nan=True, rtol=1e-6, atol=2e-7)
    trained = time.monotonic()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    arrays = [np.full((len(CLOCK), 40, 10, 3), np.nan, dtype=np.float32) for _ in (0, 1)]
    tasks = [(alt, i, j) for _, _, i, j in windows for alt in (0, 1)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for a, i, j, y in pool.map(month, tasks):
            arrays[a][i:j] = y
    checks = {}
    for i, x in enumerate(arrays):
        path = OUTPUT / f"scores-{i}.npy"
        require(
            np.array_equal(np.isfinite(x[windows[0][2] :, :, 1, 0]), TAPE[i][windows[0][2] :]), "事前预测缺失"
        )
        np.save(path, x, allow_pickle=False)
        checks[path.name] = digest(path)
    write_csv(OUTPUT / "training.csv", ["起点", "训练终止", "生效", "失效", "训练机会", "有效小时"], learned)
    np.savez_compressed(
        OUTPUT / "params.npz",
        models=np.stack(list(WEIGHTS.values())),
        clock=np.array(CLOCK),
        windows=np.array(windows),
        center=STATS["scales"][0],
        spread=STATS["scales"][1],
    )
    files = {k: digest(OUTPUT / k) for k in ("training.csv", "params.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "arrays": checks,
            "prep": ready - t,
            "train": trained - ready,
            "elapsed": time.monotonic() - t,
            "opportunities": int(TAPE[0][windows[0][2] :].sum()),
        },
    )
    print(
        "训练复核", len(windows), int(TAPE[0][windows[0][2] :].sum()), trained - ready, time.monotonic() - t
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
