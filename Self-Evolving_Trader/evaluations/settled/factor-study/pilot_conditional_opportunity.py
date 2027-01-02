from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sklearn
from pilot_matched_context import market
from pilot_rolling_scores import history
from pressure_audit import HOME

from sim.conditional_opportunity import blocks, fit, outcomes, predict, strongest
from sim.context_library import interval
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "conditional-opportunity-251"
PLAN = OUTPUT.with_suffix(".json")
KEY = "d2c1563d6345816e222a81cb7fc7d960d8ccbd8a3e1468b6f3d892425434ae0b"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/conditional_opportunity.py")),
    }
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


DATA = {}
TARGET = {}
Y = {}
CLOCK = []


def setup():
    for a in (0, 1):
        stamps, net, status = history(a, SPEC["逐仓"])
        if not a:
            CLOCK.extend(stamps.tolist())
        np.testing.assert_array_equal(stamps, CLOCK)
        segment = interval(market(a, "clock"), SPEC["偏移"])
        features = market(a, "x")[segment].reshape(len(stamps), 40, -1)
        mask = market(a, "safe")[segment].reshape(len(stamps), 40)
        DATA[a] = features, mask
        Y[a] = net.reshape(2, len(stamps), 40, 3), status.reshape(2, len(stamps), 40, 3)
        if not a:
            TARGET["y"] = outcomes(*Y[a], mask, SPEC)
    return blocks(np.asarray(CLOCK), SPEC)


def evaluate(task):
    section, kind, h = task
    a, b, i, j = section
    model, width, n = fit(DATA[0][0], TARGET["y"], DATA[0][1], section, SPEC["参数"], kind, h)
    out = []
    tests = []
    for alt in (0, 1):
        raw, eligible = DATA[alt]
        score = predict(model, width, raw[i:j], eligible[i:j])
        if not alt:
            sample = predict(model, width, raw[i : i + 9], eligible[i : i + 9])
            np.testing.assert_array_equal(score[:9], sample)
        elif CLOCK[j - 1] < SPEC["切分"]:
            np.testing.assert_array_equal(score, out[0])
        out.append(score)
        pick = strongest(score, eligible[i:j])
        selected = np.flatnonzero(pick >= 0)
        for e in (0, 1):
            values, status = Y[alt]
            result = values[e, i + selected, pick[selected], h]
            code = status[e, i + selected, pick[selected], h]
            actual = result[code == 0]
            tests.append(
                [
                    kind,
                    SPEC["期限"][h],
                    CLOCK[a],
                    CLOCK[b - 1] + 3600,
                    CLOCK[i],
                    CLOCK[j - 1] + 3600,
                    n,
                    width,
                    alt,
                    e,
                    len(selected),
                    int((code < 0).sum()),
                    len(actual),
                    int((code > 0).sum()),
                    int((actual > 0).sum()),
                    int((actual >= SPEC["目标"]).sum()),
                    float(actual.sum()),
                ]
            )
    return i, j, kind, h, out, tests


def main(workers):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    folds = setup()
    require(len(folds) == 18, "双月窗口遗漏")
    jobs = [(args, k, h) for args in folds for h in range(3) for k in range(8)]
    first = time.monotonic()
    print("双月前向训练", len(jobs), first - t, flush=True)
    rows = []
    scores = [np.full((len(CLOCK), 40, 8, 3), np.nan, np.float32) for _ in range(2)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for number, (i, j, k, h, predictions, tests) in enumerate(pool.map(evaluate, jobs)):
            for alt, z in enumerate(predictions):
                scores[alt][i:j, :, k, h] = z
            rows.extend(tests)
            if number % 96 == 95:
                print("训练进度", number + 1, len(jobs), time.monotonic() - t, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    blocksums = {}
    for alt, estimate in enumerate(scores):
        start = folds[0][2]
        valid = DATA[alt][1][start:]
        require(
            np.isfinite(estimate[start:][valid]).all() and not np.isfinite(estimate[start:][~valid]).any(),
            "无效交易进入候选",
        )
        name = f"scores-{alt}.npy"
        np.save(OUTPUT / name, estimate, allow_pickle=False)
        blocksums[name] = digest(OUTPUT / name)
    write_csv(
        OUTPUT / "scores.csv",
        [
            "模型",
            "持有",
            "训练开始",
            "训练终止",
            "预测开始",
            "预测终止",
            "训练数",
            "特征数",
            "名单",
            "环境",
            "动作",
            "未成交",
            "有效",
            "风险",
            "盈利",
            "达标",
            "独立净额和",
        ],
        rows,
    )
    np.savez_compressed(OUTPUT / "periods.npz", clock=np.array(CLOCK), intervals=np.array(folds))
    files = {k: digest(OUTPUT / k) for k in ("scores.csv", "periods.npz")}
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "arrays": blocksums,
            "sklearn": sklearn.__version__,
            "models": len(jobs),
            "elapsed": time.monotonic() - t,
            "prep": first - t,
        },
    )
    print("完成", len(rows), len(jobs), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
