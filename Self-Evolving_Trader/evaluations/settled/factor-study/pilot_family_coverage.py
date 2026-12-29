from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pressure_audit import HOME

from sim.family_coverage import KINDS, coverage, daily_ceiling
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "family-coverage-202"
PLAN = OUTPUT.with_suffix(".json")
KEY = "2b658b5fbcc6509fe0c6ce900fbd66d2cc47f6ef51a89d3640ec418cd950d1f9"
SPEC = read(PLAN)["design"]
CATALOG = HOME / "rotation-library-199"


def main():
    launched = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "研究输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/family_coverage.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == h for f, h in old["files"].items()),
            "输出变化",
        )
        return
    offset = SPEC["参考天数"]
    with (
        np.load(CATALOG / "targets.npz", allow_pickle=False) as targets,
        np.load(CATALOG / "days.npz", allow_pickle=False) as report,
    ):
        keys = targets["jobs"]
        times = targets["series"][offset:]
        directions = targets["choices"][:, :, :, :, offset:]
        state = report["status"][:, :, :, :, offset:]
        actual = report["ledger"][:, :, :, :, offset:]
    require(len(keys) == 36 and len(times) == SPEC["期间"], "候选数或时间不符")
    rows = []
    segments = []
    trials = []
    for alt in (0, 1):
        for e in (0, 1):
            for ban in (0, 1):
                prefix = [e, ban, alt]
                ix = np.s_[:, e, ban, alt]
                book = actual[ix]
                phases, counts = daily_ceiling(
                    directions[ix], book[:, :, 5], book[:, :, 13], state[ix], SPEC["日目标"]
                )
                stats, groups = coverage(times, phases, SPEC["天数"], SPEC["偏移"])
                rows.append([*prefix, *stats])
                segments.extend(
                    [*prefix, int(t), KINDS[int(label)], *count]
                    for t, label, count in zip(times, phases, counts, strict=True)
                )
                trials.extend([*prefix, int(times[i]), *values] for i, values in enumerate(groups))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    head = ["环境", "剔除", "名单"]
    fields = [
        "最多达标连续",
        "达标起点",
        "最长有目标持续",
        "有目标起点",
        "滚动起点数",
        "全通过",
        "有空白日",
        "单月最高达标",
        "最少空白",
        "自然月",
        "有目标全月",
        "全月通过",
    ]
    require(all(len(r) == len(head) + len(fields) + len(KINDS) for r in rows), "汇总字段有误")
    write_csv(OUTPUT / "coverage.csv", [*head, *KINDS, *fields], rows)
    write_csv(
        OUTPUT / "days.csv",
        [
            *head,
            "日期",
            "类别",
            "有目标策略数",
            "有交易策略数",
            "盈利策略数",
            "达标策略数",
            "未知数",
            "诊断最高净额",
        ],
        segments,
    )
    write_csv(OUTPUT / "periods.csv", [*head, "日期", *KINDS], trials)
    files = {k: digest(OUTPUT / k) for k in ("coverage.csv", "days.csv", "periods.csv")}
    frozen(proof, {**meta, "files": files, "elapsed": time.monotonic() - launched})
    print("覆盖核对", rows[0], len(segments), len(trials))


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数缺失")
    main()
