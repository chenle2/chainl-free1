from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    MEASURES,
    QUEUE,
    YEARS,
    configure,
    execute,
    portion,
    settings,
    shortlist,
    simulate,
    summarize,
)
from pilot_minimum_orders import SPEC as TERMS
from pilot_minimum_orders import matched
from pressure_audit import HOME

from sim.entry_budget import combine, reserve
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.phase_prediction import crossing, outcomes, predict
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "signal-projection-141"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a20fbe594265f3dac6e62c82fcb1bb29e1b6dd73f38dca3618c083d0e0fff593"
SPEC = read(PLAN)["design"]
PROJECTIONS = {}


def adjust(key, job, state, cfg, ref, features, threshold, mode):
    args = list(portion(key, 0, 12))
    held, original = features
    raw = args[6]
    queue = QUEUE[key][1]
    unit = cfg[1] * 0.98
    floor = args[2][:, 2]
    available = reserve(
        raw, original, held.direction, floor, args[1], threshold, unit, TERMS["起点"], TERMS["斜率"], 1
    )
    signal = crossing(available, PROJECTIONS[key][mode], args[1], floor, unit)
    args[6] = np.where(signal, available, 0.0)
    eligible = shortlist(*args[1:8], args[9], cfg)
    args[6], added = combine(raw, original, eligible, args[6], queue)
    final = shortlist(*args[1:8], args[9], cfg)
    require(np.array_equal(final[original != 0], original[original != 0]), "原始目标被替换")
    require((final[added] != 0).all(), "新增目标无法下单")
    current = execute(key, job, state, args, cfg, np.ones_like(raw), int(added.sum()))
    current.stats = np.r_[
        current.stats,
        ((current.orders != 0) & (ref.orders == 0)).sum(),
        ((current.orders == 0) & (ref.orders != 0)).sum(),
        (abs(current.orders - ref.orders) > 1e-7).sum(),
    ]
    delay = 2 if mode == 4 else 1
    opportunities = np.where(added, current.orders, 0)
    scores = outcomes(opportunities, original, args[1], delay)
    return current, scores


def batch(job):
    _, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    variants = [(0.0, 0)] + [(t, m) for t in SPEC["阈值"] for m in range(1, len(SPEC["规则"]))]
    rows, attribution, daily, pairs = [], [], [], []
    for threshold, mode in variants:
        current = {}
        scores = {}
        for key in YEARS:
            year = key[0]
            if not mode:
                current[key], scores[key] = ref[key], np.zeros(4, dtype=int)
                continue
            state = (SPEC["资金"], -1, SPEC["资金"], False) if year <= 2023 else current[year - 1, 0].end
            current[key], scores[key] = adjust(key, job, state, cfg, ref[key], features[key], threshold, mode)
        if threshold == SPEC["主阈值"] and mode == 1:
            pairs.extend(matched(141, job, ref, current))
        for start, alt in ((2022, 0), (2023, 0), (2023, 1)):
            row, items, days = summarize(job, threshold, mode, start, alt, current, ref)
            period = [(2022, 0)] if start == 2022 else [(2023, 0), (2024, 0), (2025, 0), (2026, alt)]
            rows.append([*row, *np.sum([scores[k] for k in period], axis=0)])
            attribution.extend(items)
            daily.append(np.pad(days, (0, 1454 - len(days)), constant_values=np.nan))
    return rows, attribution, np.stack(daily), pairs


def publish(destination, data, meta, parameter):
    destination.mkdir(parents=True, exist_ok=True)
    key = "规模 入场 高费 退出 " + parameter + " 规则 开始年 名单 "
    metrics = "小时 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 开仓额 平仓额 干预目标 缺价 移除 递补 取消 改单 最差日 增量 每小时增量 回撤增量 去五日 去一币 最大贡献币 改善日 恶化日 可验证 同向 反向 未选中"
    side = ["数量", "入价", "离场", "类型", "毛收益", "手续费", "资金费", "净额"]
    fields = ["研究", "规模", "入场", "高费", "退出", "年", "名单", "币种", "开仓", "分类"]
    fields.extend([p + c for p in ("原", "新") for c in side] + ["增量"])
    files = {}
    for i, name, columns in [
        (0, "profiles", (key + metrics).split()),
        (1, "assets", (key + "币种 增量").split()),
        (3, "positions", fields),
    ]:
        path = destination / (name + ".csv")
        rows = [row for d in data for row in d[i]]
        require(all(len(r) == len(columns) for r in rows), "字段数量不匹配")
        write_csv(path, columns, rows)
        files[path.name] = digest(path)
    daily = destination / "daily.npz"
    np.savez_compressed(daily, pnl=np.concatenate([d[2] for d in data]))
    files[daily.name] = digest(daily)
    frozen(destination / "proof.json", {**meta, "files": files})


def main(workers):
    plan = read(PLAN)
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in plan["inputs"].items()), "研究输入不一致"
    )
    start = time.monotonic()
    target = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/phase_prediction.py"))}
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / k) == h for k, h in proof["files"].items()), "归档文件变化")
        print("已验证归档", OUTPUT)
        return
    configure()
    for key in YEARS:
        args = portion(key, 0, 12)
        PROJECTIONS[key] = predict(args[6], args[1], SPEC["周期"])
        for a, b in args[1]:
            stop = a + (b - a) // 2
            partial = predict(args[6][a:stop], [(0, stop - a)], SPEC["周期"])
            np.testing.assert_allclose(partial, PROJECTIONS[key][:, a:stop], rtol=0, atol=1e-10)
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("目标核对", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    publish(OUTPUT, data, {**meta, "elapsed": time.monotonic() - start}, "阈值")
    print("提前信号复核", len(data), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
