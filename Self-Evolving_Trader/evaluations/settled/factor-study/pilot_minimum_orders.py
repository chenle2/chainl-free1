from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    DATA,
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
from pilot_breadth_exit import OUTPUT as PRIOR
from pilot_breadth_exit import SPEC as PREVIOUS
from pressure_audit import HOME

from sim.entry_budget import combine, reserve
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "minimum-orders-140"
PLAN = OUTPUT.with_suffix(".json")
KEY = "ff3a73e5da6528b8beae442e2e13b44dbc9705a3541ecbba4d28f2dd0cdac8b4"
SPEC = read(PLAN)["design"]


def positions(key, season):
    src = DATA[key]
    result = {}
    pending = {}
    for e in season.trades:
        t, j, reason = map(int, e[:3])
        h = (t - int(src.clock[0])) // 3600
        name = str(src.symbols[h, j])
        if not reason:
            require(j not in pending, "原合约尚未平仓")
            pending[j] = [t, h, e[3], e[3], e[4], e[5], 0.0, 0.0]
            continue
        opened, last, initial, qty, price, fee, funding, gross = pending[j]
        require(e[9] == opened and abs(qty - e[14]) < 1e-7, "平仓数量与上次状态不一致")
        funding += qty * src.hour[last + 1 : h + 1, j, 2].sum()
        gross -= e[3] * (e[4] - price)
        qty += e[3]
        fee += e[5]
        if abs(qty) >= 1e-8:
            pending[j] = [opened, h, initial, qty, price, fee, funding, gross]
            continue
        require((name, opened) not in result, "重复开仓记录")
        result[name, opened] = [initial, price, t, reason, gross, fee, funding, gross - fee - funding]
        del pending[j]
    require(not pending, "存在未闭合的成交")
    require(abs(sum(r[-1] for r in result.values()) - season.pnl.sum()) < 1e-6, "逐笔损益与净值差异")
    return result


def matched(study, job, original, updated):
    rows = []
    empty = [0.0] * 8
    for key in YEARS:
        left = positions(key, original[key])
        right = positions(key, updated[key])
        for name, t in sorted(set(left) | set(right)):
            old = left.get((name, t), empty)
            new = right.get((name, t), empty)
            if not old[0]:
                label = "新增"
            elif not new[0]:
                label = "取消"
            elif abs(old[0] - new[0]) > 1e-7 or abs(old[1] - new[1]) > 1e-7:
                label = "入场差异"
            elif new[2] < old[2]:
                label = "提前平仓"
            elif new[2] > old[2]:
                label = "延后平仓"
            else:
                label = "同一时点平仓"
            rows.append([study, *job, *key, name, t, label, *old, *new, new[-1] - old[-1]])
    return rows


def adjust(key, job, state, cfg, ref, features, threshold, mode):
    args = list(portion(key, 0, 12))
    held, original = features
    raw = args[6]
    queue = QUEUE[key][1]
    proposed = reserve(
        raw,
        original,
        held.direction,
        args[2][:, 2],
        args[1],
        threshold,
        cfg[1] * 0.98,
        SPEC["起点"],
        SPEC["斜率"],
        mode,
    )
    args[6] = proposed
    eligible = shortlist(*args[1:8], args[9], cfg)
    args[6], added = combine(raw, original, eligible, proposed, queue)
    final = shortlist(*args[1:8], args[9], cfg)
    require(np.array_equal(final[original != 0], original[original != 0]), "原始目标被替换")
    require((final[added] != 0).all(), "新增目标无法下单")
    scale = np.ones_like(raw)
    if mode == 6:
        scale[added] = 0
    current = execute(key, job, state, args, cfg, scale, int(added.sum()))
    current.stats = np.r_[
        current.stats,
        ((current.orders != 0) & (ref.orders == 0)).sum(),
        ((current.orders == 0) & (ref.orders != 0)).sum(),
        (abs(current.orders - ref.orders) > 1e-7).sum(),
    ]
    return current


def batch(job):
    size, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    pairs = []
    if size == SPEC["主规模"]:
        prior = simulate(job, cfg, 1, PREVIOUS["主窗口"], ref, features)
        pairs.extend(matched(139, job, ref, prior))
    variants = [(0.0, 0)] + [(t, m) for t in SPEC["阈值"] for m in range(1, len(SPEC["规则"]))]
    rows, attribution, daily = [], [], []
    for threshold, mode in variants:
        current = {}
        if mode:
            for key in YEARS:
                year = key[0]
                state = (SPEC["资金"], -1, SPEC["资金"], False) if year <= 2023 else current[year - 1, 0].end
                current[key] = adjust(key, job, state, cfg, ref[key], features[key], threshold, mode)
        else:
            current = ref
        if threshold == SPEC["主阈值"] and mode == 1:
            pairs.extend(matched(140, job, ref, current))
        for start, alt in ((2022, 0), (2023, 0), (2023, 1)):
            row, items, days = summarize(job, threshold, mode, start, alt, current, ref)
            rows.append(row)
            attribution.extend(items)
            daily.append(np.pad(days, (0, 1454 - len(days)), constant_values=np.nan))
    return rows, attribution, np.stack(daily), pairs


def main(workers):
    plan = read(PLAN)
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in plan["inputs"].items()), "研究输入不一致"
    )
    start = time.monotonic()
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(proof["plan"] == KEY and proof["script"] == digest(Path(__file__)), "研究程序版本变化")
        require(proof["budget"] == digest(Path("sim/entry_budget.py")), "订单规则版本变化")
        require(all(digest(OUTPUT / k) == h for k, h in proof["files"].items()), "归档文件变化")
        print("已验证归档", OUTPUT)
        return
    require(read(PRIOR / "proof.json")["factors"] == digest(Path("sim/breadth.py")), "行情因子版本变化")
    configure()
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("信号验证", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    key = "规模 入场 高费 退出 阈值 规则 开始年 名单 "
    metrics = "小时 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 开仓额 平仓额 干预目标 缺价 移除 递补 取消 改单 最差日 增量 每小时增量 回撤增量 去五日 去一币 最大贡献币 改善日 恶化日"
    side = ["数量", "入价", "离场", "类型", "毛收益", "手续费", "资金费", "净额"]
    fields = (
        ["研究", "规模", "入场", "高费", "退出", "年", "名单", "币种", "开仓", "分类"]
        + [p + c for p in ("原", "新") for c in side]
        + ["增量"]
    )
    files = {}
    for i, name, columns in [
        (0, "profiles", (key + metrics).split()),
        (1, "assets", (key + "币种 增量").split()),
        (3, "positions", fields),
    ]:
        path = OUTPUT / (name + ".csv")
        rows = [row for d in data for row in d[i]]
        require(all(len(r) == len(columns) for r in rows), "字段数量不匹配")
        write_csv(path, columns, rows)
        files[path.name] = digest(path)
    daily = OUTPUT / "daily.npz"
    np.savez_compressed(daily, pnl=np.concatenate([d[2] for d in data]))
    files[daily.name] = digest(daily)
    frozen(
        target,
        {
            "plan": KEY,
            "script": digest(Path(__file__)),
            "budget": digest(Path("sim/entry_budget.py")),
            "files": files,
            "elapsed": time.monotonic() - start,
        },
    )
    print("小额交易复核", len(data), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
