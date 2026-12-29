from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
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
from pilot_minimum_orders import OUTPUT as PREVIOUS
from pilot_minimum_orders import SPEC as TERMS
from pilot_minimum_orders import matched
from pressure_audit import HOME
from pressure_detailed_oi import BOOK

from sim.entry_budget import combine, reserve
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.monthly_entry import Trades, factors, fit
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "monthly-feedback-142"
PLAN = OUTPUT.with_suffix(".json")
KEY = "032aa5c18cceccdb2d0aa3872dbe3161dbf457dd1f6d7b01dcdf2cea6ffd6be7"
SPEC = read(PLAN)["design"]
FORECAST = {}


def calendar(key, i):
    return (key[0] - 2022) * 12 + i


def observations(key):
    market = DATA[key]
    values = []
    args = portion(key, 0, 12)
    for i, (a, b) in enumerate(market.spans):
        stamps, names, _, _, raw, times = BOOK[key[0], key[1], i]
        np.testing.assert_array_equal(times, market.clock[a:b])
        np.testing.assert_array_equal(stamps[958:-2] + 7200, times)
        np.testing.assert_array_equal(names, market.symbols[a])
        rank, tape, delayed = args[6][a:b], args[4][a:b], raw[934:-2]
        panel, labels, split = factors(rank, tape, delayed, SPEC["分钟"])
        point = len(rank) // 2
        prefix = factors(rank[:point], tape[:point], delayed[: point + 24], SPEC["分钟"])[0]
        np.testing.assert_allclose(panel[:point], prefix, rtol=0, atol=1e-10, equal_nan=True)
        values.append(panel)
    return np.concatenate(values), labels, split


def labels_by_path(inputs):
    data = defaultdict(list)
    with (PREVIOUS / "positions.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["研究"]) != 140 or float(row["规模"]) != 1 or int(row["高费"]):
                continue
            require(int(row["入场"]) == 15 and int(row["退出"]) == 1, "训练样本执行环境不一致")
            key = int(row["年"]), int(row["名单"])
            market = DATA[key]
            stamp = int(row["开仓"])
            h = (stamp - int(market.clock[0])) // 3600
            require(market.clock[h] + 900 == stamp, "开仓时刻不一致")
            m = int(np.searchsorted(market.spans[:, 1], h, side="right"))
            j = list(market.symbols[h]).index(row["币种"])
            x = inputs[key][h, j]
            for side in ("原", "新"):
                size = float(row[side + "数量"])
                if not size:
                    continue
                require(size * x[0] > 0, "训练方向和目标方向不一致")
                end = int(row[side + "离场"])
                value = float(row[side + "净额"]) / (abs(size) * float(row[side + "入价"]))
                data[key, side].append((calendar(key, m), stamp, end, value, x))
    result = {}
    for alternate in (0, 1):
        for side in ("原", "新"):
            rows = [v for k in YEARS if k[0] != 2026 or k[1] == alternate for v in data[k, side]]
            result[alternate, side] = Trades(*(np.asarray(c) for c in zip(*rows, strict=True)))
    return result


def prepare():
    inputs = {}
    for key in YEARS:
        inputs[key], labels, split = observations(key)
    trades = labels_by_path(inputs)
    logs = []
    schema = {
        "原": slice(None),
        "价格": slice(0, split),
        "持仓": slice(split, None),
        "新": slice(None),
        "时间": slice(None),
    }
    for key in YEARS:
        source = DATA[key]
        for months in SPEC["窗口"]:
            for name, columns in schema.items():
                side = "新" if name == "新" else "原"
                raw = trades[key[1], side]
                sample = Trades(raw.month, raw.opened, raw.closed, raw.returns, raw.inputs[:, columns])
                scores = np.full(inputs[key].shape[:2], np.nan)
                FORECAST[key, months, name] = scores
                if key[0] == 2022:
                    continue
                for month, (a, b) in enumerate(source.spans):
                    start = int(source.clock[a])
                    model = fit(
                        sample,
                        calendar(key, month),
                        start,
                        months,
                        SPEC["延迟"],
                        SPEC["最少"],
                        SPEC["正则"],
                        SPEC["限制"],
                        SPEC["截尾"],
                        name == "时间",
                    )
                    if model is None:
                        continue
                    require(model.latest <= start - SPEC["延迟"], "未来结算被用于预测")
                    scores[a:b] = model.estimate(inputs[key][a:b, :, columns])
                    for factor, mean, std, weight in zip(
                        labels[columns], model.average, model.scale, model.coef, strict=True
                    ):
                        logs.append(
                            [
                                *key,
                                month + 1,
                                start,
                                months,
                                name,
                                model.count,
                                model.latest,
                                model.intercept,
                                factor,
                                mean,
                                std,
                                weight,
                            ]
                        )
    return logs


def adjust(key, job, state, cfg, ref, features, months, mode):
    args = list(portion(key, 0, 12))
    held, selected = features
    raw = args[6]
    scale = np.ones_like(raw)
    changed = 0
    if mode != 5:
        name = {2: "价格", 3: "持仓", 7: "时间"}.get(mode, "原")
        score = FORECAST[key, months, name]
        suppress = score > 0 if mode == 4 else score < 0
        scale[suppress] = 0
        changed += int((suppress & (selected != 0) & (held.direction == 0)).sum())
    if mode in (5, 6):
        proposals = reserve(
            raw,
            selected,
            held.direction,
            args[2][:, 2],
            args[1],
            SPEC["补入门槛"],
            cfg[1] * 0.98,
            TERMS["起点"],
            TERMS["斜率"],
            1,
        )
        args[6] = np.where(FORECAST[key, months, "新"] > 0, proposals, 0.0)
        eligible = shortlist(*args[1:8], args[9], cfg)
        args[6], added = combine(raw, selected, eligible, args[6], QUEUE[key][1])
        scale[added] = 1
        changed += int(added.sum())
    current = execute(key, job, state, args, cfg, scale, changed)
    current.stats = np.r_[
        current.stats,
        ((current.orders != 0) & (ref.orders == 0)).sum(),
        ((current.orders == 0) & (ref.orders != 0)).sum(),
        (abs(current.orders - ref.orders) > 1e-7).sum(),
    ]
    return current


def batch(job):
    _, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    variants = [(0, 0)] + [(t, m) for t in SPEC["窗口"] for m in range(1, len(SPEC["规则"]))]
    rows, assets, daily, pairs = [], [], [], []
    for months, mode in variants:
        current = {}
        for key in YEARS:
            year = key[0]
            if not mode or year == 2022:
                current[key] = ref[key]
                continue
            state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
            current[key] = adjust(key, job, state, cfg, ref[key], features[key], months, mode)
        if months == SPEC["主窗口"] and mode == 1:
            pairs.extend(r for r in matched(142, job, ref, current) if r[5] != 2022)
        for alt in (0, 1):
            row, items, days = summarize(job, months, mode, 2023, alt, current, ref)
            annual = [
                float((current[k].pnl - ref[k].pnl).sum())
                for k in ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
            ]
            rows.append([*row, *annual])
            assets.extend(items)
            daily.append(days)
    return rows, assets, np.stack(daily), pairs


def publish(destination, data, meta, parameter):
    key = "规模 入场 高费 退出 " + parameter + " 规则 开始年 名单 "
    fields = "小时 净收益 每小时 回撤 日损 开仓 手续费 资金费 止损 开仓额 平仓额 干预目标 缺价 移除 递补 取消 改单 最差日 增量 每小时增量 回撤增量 去五日 去一币 最大贡献币 改善日 恶化日"
    annual = ["增量2023", "增量2024", "增量2025", "增量2026"]
    with (PREVIOUS / "positions.csv").open(encoding="utf-8-sig") as entry:
        positions = next(csv.reader(entry))
    files = {}
    for index, file, names in [
        (0, "profiles.csv", (key + fields).split() + annual),
        (1, "assets.csv", (key + "币种 增量").split()),
        (3, "positions.csv", positions),
    ]:
        values = [row for block in data for row in block[index]]
        require(all(len(row) == len(names) for row in values), "结果字段异常")
        write_csv(destination / file, names, values)
        files[file] = digest(destination / file)
    np.savez_compressed(destination / "daily.npz", pnl=np.concatenate([v[2] for v in data]))
    files["daily.npz"] = digest(destination / "daily.npz")
    frozen(destination / "proof.json", {**meta, "files": files})


def main(workers):
    plan = read(PLAN)
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in plan["inputs"].items()), "研究输入不一致"
    )
    start = time.monotonic()
    target = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/monthly_entry.py"))}
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "版本变化")
        require(all(digest(OUTPUT / k) == h for k, h in proof["files"].items()), "归档变化")
        require(proof["training"] == digest(OUTPUT / "training.csv"), "训练记录变化")
        print("已验证归档", OUTPUT)
        return
    configure()
    logs = prepare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "training.csv"
    write_csv(
        path,
        [
            "年份",
            "名单",
            "月份",
            "起点",
            "窗口",
            "模型",
            "样本",
            "最后结算",
            "截距",
            "变量",
            "均值",
            "尺度",
            "系数",
        ],
        logs,
    )
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("训练完成", len(logs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    publish(OUTPUT, data, {**meta, "training": digest(path), "elapsed": time.monotonic() - start}, "窗口")
    print("月度更新复核", len(data), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
