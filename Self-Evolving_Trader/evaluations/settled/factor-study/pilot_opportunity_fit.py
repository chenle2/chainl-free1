from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sklearn
from pilot_breadth_exit import YEARS
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_single_opportunity import LENGTHS, block_path
from pilot_single_opportunity import OUTPUT as PREVIOUS
from pressure_audit import HOME
from sklearn.ensemble import HistGradientBoostingRegressor

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.market_opportunity import (
    directional_inputs,
    execution_target,
    supervised,
    time_cohort,
)
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "opportunity-fit-178"
PLAN = OUTPUT.with_suffix(".json")
KEY = "bdd9558272164a23e0e55fe11807cff70ebc753c683ad013a5dd37533bd2caeb"
SPEC = read(PLAN)["design"]
MATRICES = {}
FIELDS = []
TRIALS = {}
OFFSET = SPEC["时区"]


def slice_inputs(block, first, end):
    raw = (block[k][first:end] for k in ("clock", "tape", "mark", "market", "weights", "blocked"))
    return directional_inputs(*raw, SPEC["输入分钟"], OFFSET, SPEC["异常波幅"])


def feature_set(block):
    x = []
    allowed = []
    safe = []
    for a, b in block["ranges"]:
        whole = slice_inputs(block, a, b)
        cut = a + (b - a) // 2
        earlier = slice_inputs(block, a, cut)
        for j in range(3):
            np.testing.assert_array_equal(earlier[j], whole[j][: cut - a])
        x.append(whole[0])
        allowed.append(whole[1])
        safe.append(whole[2])
        if not FIELDS:
            FIELDS.extend(whole[3])
        require(FIELDS == whole[3] and whole[4] == 5, "特征顺序变化")
    return (np.concatenate(x), np.concatenate(allowed), np.concatenate(safe))


def labels(key, manifest):
    values = []
    status = []
    target = int(np.flatnonzero(LENGTHS == SPEC["期限"])[0])
    for env in (0, 1):
        path = block_path((env, SPEC["杠杆"], key))
        require(digest(path) == manifest[str(path.relative_to(PREVIOUS))], "训练标签来源发生变化")
        with np.load(path, allow_pickle=False) as record:
            values.append(record["values"][:, :, :, target])
            status.append(record["status"][:, :, :, target])
    return execution_target(np.stack(values), np.stack(status), SPEC["名义保证金"])


def prepare():
    blocks = load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 4)
    material = {k: feature_set(v) for k, v in blocks.items()}
    manifest = read(PREVIOUS / "proof.json")["labels"]
    targets = {k: labels(k, manifest) for k in YEARS[1:5]}
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        clock = np.concatenate([blocks[k]["clock"] for k in keys])
        matrix, mask, safe = [np.concatenate([material[k][j] for k in keys]) for j in range(3)]
        target = np.concatenate([targets[k] for k in keys]) if alt == 0 else None
        if alt == 0:
            require(np.isfinite(target[mask]).all(), "合法动作的训练结果未到齐")
        else:
            np.testing.assert_array_equal(clock, MATRICES[0][0])
        MATRICES[alt] = (clock, matrix, mask, safe, target)
    months = ((MATRICES[0][0] + OFFSET) // 86400).astype("datetime64[D]").astype("datetime64[M]")
    for month in np.unique(months):
        label = str(month)
        if SPEC["开始"] <= label <= SPEC["结束"]:
            index = np.flatnonzero(months == month)
            TRIALS[label] = int(index[0]), int(index[-1] + 1)
    require(len(TRIALS) == 36, "滚动测试月份不全")


def compute(job):
    label, method = job
    clock, matrix, mask, _, target = MATRICES[0]
    first, last = TRIALS[label]
    ids = time_cohort(
        clock, clock[first], SPEC["训练日"], SPEC["隔离日"], SPEC["入场间隔"], SPEC["训练阶段"], OFFSET
    )
    chosen = 5 if method == 0 else len(FIELDS)
    x, y, w = supervised(matrix, target, mask, ids, chosen)
    model = HistGradientBoostingRegressor(**SPEC["树"])
    model.fit(x, y, sample_weight=w)
    scores = []
    rows = []
    for alt in (0, 1) if label[:4] == "2026" else (0,):
        _, inputs, active, _, _ = MATRICES[alt]
        eligible = active[first:last]
        output = np.full(eligible.shape, np.nan, dtype=np.float64)
        output[eligible] = model.predict(inputs[first:last, :, :, :chosen][eligible])
        require(np.isfinite(output[eligible]).all(), "预测值异常")
        scores.append((alt, output))
        rows.append(
            [
                label,
                method,
                alt,
                int(clock[ids[0]]),
                int(clock[ids[-1]]),
                int(clock[first]),
                int(clock[last - 1]),
                len(y),
                len(ids),
                chosen,
                int(eligible.sum()),
                int((output > 0).sum()),
                float(y.mean()),
                float(np.mean(output[eligible])),
            ]
        )
    return job, scores, rows


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "登记资料变化",
    )
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/market_opportunity.py")),
        "library": sklearn.__version__,
    }
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "已登记预测发生变化",
        )
        print("预测复核通过")
        return
    prepare()
    jobs = [(month, i) for month in sorted(TRIALS) for i in range(2)]
    launch = time.monotonic()
    print("特征和逐月时序已核验", len(FIELDS), len(jobs), launch - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers), mp_context=get_context("fork")) as pool:
        results = list(pool.map(compute, jobs))
    score = np.full((2, 2, *MATRICES[0][2].shape), np.nan)
    rows = []
    for (label, i), scores, reports in results:
        a, b = TRIALS[label]
        for alt, values in scores:
            score[i, alt, a:b] = values
            if alt == 0 and label < "2026-01":
                score[i, 1, a:b] = values
        rows.extend(reports)
    first = TRIALS[SPEC["开始"]][0]
    eligible = np.stack([MATRICES[alt][2] for alt in (0, 1)])
    safe = np.stack([MATRICES[alt][3] for alt in (0, 1)])
    eligible[:, :first] = False
    safe[:, :first] = False
    for method in (0, 1):
        np.testing.assert_array_equal(np.isfinite(score[method]), eligible)
    sample = compute(jobs[-1])
    for alt, values in sample[1]:
        a, b = TRIALS[jobs[-1][0]]
        np.testing.assert_array_equal(values, score[1, alt, a:b])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUTPUT / "predictions.npz", scores=score, eligible=eligible, safe=safe, clock=MATRICES[0][0]
    )
    write_csv(
        OUTPUT / "training.csv",
        [
            "月份",
            "模型",
            "名单",
            "训练起点",
            "最后决策",
            "测试起点",
            "测试末时",
            "记录",
            "训练时点",
            "特征数",
            "预测数",
            "正预测数",
            "样本平均",
            "预测平均",
        ],
        rows,
    )
    files = {k: digest(OUTPUT / k) for k in ("predictions.npz", "training.csv")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "fields": FIELDS,
            "models": len(jobs),
            "predictions": int(eligible.sum()),
            "prep": launch - start,
            "training": time.monotonic() - launch,
        },
    )
    print("滚动预测已核对", len(jobs), int(eligible.sum()), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
