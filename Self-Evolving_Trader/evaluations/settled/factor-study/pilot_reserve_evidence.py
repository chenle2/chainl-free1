from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pressure_audit import HOME

from sim.decision_evidence import (
    resample_blocks,
    shifted_effects,
    simultaneous_bounds,
    without_periods,
)
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "reserve-evidence-198"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a3c9136dea042d0585d02ef8dde924a9242db78836e562f7dd7cb7c61c479f10"
SPEC = read(PLAN)["design"]
HISTORY = HOME / "reserve-shadow-195"
WARM = HOME / "reserve-warmup-197"


def inputs():
    job = []
    effects = []
    results = []
    shift_values = []
    with (
        np.load(HISTORY / "reference.npz", allow_pickle=False) as ref,
        np.load(WARM / "before.npz", allow_pickle=False) as warm,
    ):
        dates = ref["0-dates"]
        np.testing.assert_array_equal(dates, ref["1-dates"])
        for alt in (0, 1):
            for ban in (0, 1):
                matrix = ref[f"{alt}-{ban}-reference"]
                require(matrix.shape == (len(dates), 2) and np.isfinite(matrix).all(), "缺少固定本金参考观察")
                variants = {}
                for ready in (0, 1):
                    masks = warm[f"{alt}-{ban}-{ready}"]
                    for rule in range(1, 10):
                        variants[ready, rule, 0] = masks[rule]
                for lag in (7, 14, 30):
                    variants[0, 1, lag] = ref[f"{alt}-{ban}-{lag}-pause"][1]
                pauses = np.column_stack(list(variants.values()))
                for env in (0, 1):
                    net = matrix[:, env]
                    shifts = shifted_effects(net, pauses)
                    direct = -net[:, None] * pauses
                    totals = direct.sum(0)
                    np.testing.assert_allclose(totals, shifts[0], atol=1e-7, rtol=0)
                    for i, config in enumerate(variants):
                        key = (alt, ban, env, *config)
                        blocked = pauses[:, i]
                        lost = net[blocked & (net > 0)]
                        saved = net[blocked & (net < 0)]
                        require(abs(totals[i] + lost.sum() + saved.sum()) < 1e-7, "直接增量变化")
                        tail = float(np.mean(shifts[:, i] >= totals[i] - 1e-8))
                        results.append(
                            [
                                *key,
                                len(net),
                                int(blocked.sum()),
                                net.sum(),
                                net.sum() + totals[i],
                                totals[i],
                                len(lost),
                                lost.sum(),
                                len(saved),
                                -saved.sum(),
                                shifts[:, i].mean(),
                                totals[i] - shifts[:, i].mean(),
                                tail,
                                int((net >= 10).sum()),
                                int(((~blocked) & (net >= 10)).sum()),
                            ]
                        )
                        job.append(key)
                    effects.append(direct)
                    shift_values.append(shifts)
    return np.array(job), dates, np.column_stack(effects), np.column_stack(shift_values), results


def main():
    started = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "输入有修改",
    )
    cert = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/decision_evidence.py"))}
    file = OUTPUT / "proof.json"
    if file.exists():
        old = read(file)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果发生变化",
        )
        return
    jobs, days, effects, rotations, rows = inputs()
    require(jobs.shape == (168, 6) and effects.shape == rotations.shape == (1453, 168), "比较集合变化")
    periods = without_periods(days, effects, SPEC["时区"])
    for n, dataset in enumerate(rows):
        for _, _, removed, residual in periods:
            dataset.extend([str(removed[n]), residual[n]])
    matrix = []
    critical = []
    for span in SPEC["块长"]:
        rng = np.random.default_rng(SPEC["随机种子"] + span)
        base = effects / SPEC["小时"]
        estimates = resample_blocks(base, span, SPEC["重复"], rng)
        original, error, lower, joint, score = simultaneous_bounds(base, estimates, SPEC["水平"])
        critical.append([span, score, int((lower > 0).sum()), int((joint > 0).sum())])
        for i, key in enumerate(jobs):
            matrix.append(
                [
                    *key,
                    span,
                    original[i],
                    error[i],
                    lower[i] if np.isfinite(lower[i]) else None,
                    joint[i] if np.isfinite(joint[i]) else None,
                    int(np.isfinite(joint[i])),
                ]
            )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = ["名单", "剔除", "环境", "预热", "规则", "平移"]
    fields = [
        "天数",
        "停开日",
        "参考净额",
        "筛选净额",
        "直接增量",
        "错过次数",
        "错过收益",
        "减亏次数",
        "减少损失",
        "平移均值",
        "超等比例增量",
        "平移尾部比例",
        "原达标日",
        "新达标日",
        "最大正月",
        "去除最佳月",
        "最大正年",
        "去除最佳年",
    ]
    require(all(len(r) == len(header) + len(fields) for r in rows), "字段缺失")
    write_csv(OUTPUT / "effects.csv", header + fields, rows)
    write_csv(
        OUTPUT / "bounds.csv",
        header + ["块长", "每小时直接增量", "标准误", "单项下界", "联合下界", "可评估"],
        matrix,
    )
    np.savez_compressed(
        OUTPUT / "paired.npz",
        jobs=jobs,
        dates=days,
        changes=effects,
        shifts=rotations,
        months=periods[0][1],
        years=periods[1][1],
    )
    files = {k: digest(OUTPUT / k) for k in ("effects.csv", "bounds.csv", "paired.npz")}
    frozen(file, {**cert, "files": files, "thresholds": critical, "elapsed": time.monotonic() - started})
    print("配对维度", effects.shape, "临界与通过", critical, time.monotonic() - started)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数异常")
    main()
