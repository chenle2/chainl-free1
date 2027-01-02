from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_context_library import OUTPUT as CORE
from pilot_fill_attribution import OUTPUT as BASE
from pressure_audit import CASES, HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.matched_context import forward, metrics
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "matched-context-237"
PLAN = OUTPUT.with_suffix(".json")
KEY = "220cce043178c25770dc86fa9dbb8045a8f4b00a756816753c7fec05b4369dd4"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/matched_context.py"))}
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


@lru_cache(None)
def block(year, alternative, field):
    key = f"blocks/data-{year}-{alternative}-{field}.npy"
    file = CORE / key
    require(digest(file) == read(CORE / "proof.json")["arrays"][key], "输入特征摘要异常")
    return np.load(file, mmap_mode="r", allow_pickle=False)


def market(alt, field):
    return np.concatenate([block(y, a, field) for y, a in (*CASES[:3], (2026, alt))])


def evaluate(job):
    e, b, a = job
    prices = tab(BASE / "allocations.csv")
    data = prices[
        (prices.环境 == e) & (prices.名单 == a) & (prices.剔除 == b) & (prices.补单 == 0)
    ].sort_values(["首次开仓", "合约"])
    opened = data.首次开仓.to_numpy(dtype=np.int64)
    closed = data.退出.to_numpy(dtype=np.int64)
    direction = data.方向.to_numpy(dtype=int)
    gain = data.净额.to_numpy(dtype=float)
    names = data.合约.to_numpy()
    x = []
    for i, t in enumerate(opened):
        h = int(t // 3600 * 3600)
        year = int(np.datetime64(h, "s").astype("datetime64[Y]").astype(int) + 1970)
        o = a if year == 2026 else 0
        times = block(year, o, "clock")
        loc = int(np.searchsorted(times, h))
        require(times[loc] == h and t - h == (15, 18)[e] * 60, "特征时刻错误")
        (j,) = np.flatnonzero(block(year, o, "symbols")[loc] == names[i])
        x.append(block(year, o, "x")[loc, j, int(direction[i] > 0)])
    inputs = np.stack(x)
    y = gain > 0
    reference = tab(HOME / "fill-recheck-216/accounts.csv")
    (row,) = reference[
        (reference.环境 == e)
        & (reference.剔除 == b)
        & (reference.名单 == a)
        & (reference.候选 == 1)
        & (reference.隔夜规则 == 2)
        & (reference.复投 == 0.25)
        & (reference.补单 == 0)
        & (reference.维护率 == 0.05)
        & (reference.起始月 == "全程")
    ].itertuples()
    require(row.状态 == 0 and abs(row.整段净额 - gain.sum()) < 1e-6, "账户净额不同")
    predicted, pairs, proof = forward(inputs, opened, closed, direction, gain, SPEC)
    cutoff = len(opened) * 2 // 3
    early = forward(*(v[:cutoff] for v in (inputs, opened, closed, direction, gain)), SPEC)
    np.testing.assert_allclose(predicted[:cutoff], early[0], atol=1e-11, rtol=0, equal_nan=True)
    ix = [r[:3] for r in pairs if r[0] < cutoff]
    require(ix == [r[:3] for r in early[1]], "未来行情影响此前配对")
    valid = np.isfinite(predicted).all(1)
    outcomes = []
    for label, take in (
        ("全部", valid),
        ("2026", valid & (opened >= 1767196800)),
        ("以前", valid & (opened < 1767196800)),
    ):
        if not take.any():
            continue
        for k in range(predicted.shape[1]):
            outcomes.append([*job, label, k, *metrics(predicted[take, k], y[take])])
    variables = read(CORE / "proof.json")["fields"]
    detail = []
    for i, j, rank, distance, k, value in pairs:
        require(closed[j] + 86400 <= opened[i] and direction[j] == direction[i], "邻居未到期")
        detail.append(
            [
                *job,
                opened[i],
                names[i],
                direction[i],
                gain[i],
                closed[i],
                opened[j],
                names[j],
                gain[j],
                closed[j],
                rank,
                distance,
                int(y[i] != y[j]),
                int(names[i] == names[j]),
                int((opened[i] // 3600) % 24 == (opened[j] // 3600) % 24),
                variables[k] if k >= 0 else "",
                value,
                predicted[i, 0],
                predicted[i, -1],
            ]
        )
    cases = [
        [
            *job,
            int(opened[i]),
            names[i],
            direction[i],
            int(closed[i]),
            gain[i],
            float(data.名义金额.iloc[i]),
            *predicted[i],
        ]
        for i in np.flatnonzero(valid)
    ]
    return outcomes, detail, [[*job, *r] for r in proof], cases


def main(workers):
    start = time.monotonic()
    meta = verified()
    if meta is None:
        return
    for y, a in CASES:
        for field in ["clock", "symbols", "x"]:
            block(y, a, field)
    ready = time.monotonic()
    jobs = [(e, b, a) for e in (0, 1) for b in (0, 1) for a in (0, 1)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(evaluate, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    tags = ["环境", "剔除", "名单"]
    info = [
        ("scores", ["时期", "方法", "样本", "盈利", "对数损失", "Brier", "分类正确率"]),
        (
            "pairs",
            [
                "开仓",
                "合约",
                "方向",
                "净额",
                "实际平仓",
                "前例开仓",
                "前例合约",
                "前例净额",
                "前例平仓",
                "顺位",
                "原始距离",
                "相反",
                "同合约",
                "同钟点",
                "首要分歧因素",
                "新增对数几率差",
                "基础盈利概率",
                "全部盈利概率",
            ],
        ),
        ("training", ["生效", "方法", "训练数", "预测数", "最后结清", "有效特征", "迭代"]),
        ("positions", ["开仓", "合约", "方向", "平仓", "净额", "金额", *SPEC["策略"]]),
    ]
    files = {}
    for k, (name, fields) in enumerate(info):
        path = OUTPUT / (name + ".csv")
        rows = [v for r in result for v in r[k]]
        require(all(len(r) == len(tags) + len(fields) for r in rows), "表头宽度有误")
        write_csv(path, tags + fields, rows)
        files[path.name] = digest(path)
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "elapsed": time.monotonic() - start,
            "prep": ready - start,
            "pairs": sum(len(r[1]) for r in result),
        },
    )
    print("配对完成", sum(len(r[1]) for r in result), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
