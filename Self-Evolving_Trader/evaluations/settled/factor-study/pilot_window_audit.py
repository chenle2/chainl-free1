from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.paired_positions import paired
from sim.paired_resampling import bounds
from sim.rate_audit import write_csv
from sim.regime_observation import digest

STUDIES = {
    137: "holding-return-137",
    139: "breadth-exit-139",
    140: "minimum-orders-140",
    141: "signal-projection-141",
    142: "monthly-feedback-142",
}
OUTPUT = Path("evaluations/live/continuation/paired-142")
LENGTHS = (365, 366, 365, 358)


def source(tag):
    root = HOME / tag
    meta = read(root / "proof.json")
    require(digest(root.with_suffix(".json")) == meta["plan"], "实验计划变化")
    require(all(digest(root / f) == v for f, v in meta["files"].items()), "日收益或结果变化")
    with (root / "profiles.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(root / "daily.npz", allow_pickle=False) as z:
        values = z["profits"] if "profits" in z else z["pnl"]
    if len(values) != len(rows):
        rows = [r for r in rows if r["开始年"] == "2023"]
    require(len(rows) == len(values), "日收益数量不一致")
    controls = {}
    cases = []
    for row, daily in zip(rows, values, strict=True):
        if row["开始年"] != "2023":
            continue
        require(len(daily) == sum(LENGTHS) and abs(daily.sum() - float(row["净收益"])) < 1e-6, "日收益未核平")
        key = (float(row["规模"]), int(row["入场"]), int(row["高费"]), int(row["退出"]), int(row["名单"]))
        rule = int(row.get("动作", row.get("规则")))
        if not rule:
            require(key not in controls, "重复原版")
            controls[key] = daily
            continue
        parameter = float(row.get("窗口", row.get("盈幅", row.get("阈值"))))
        delta = daily - controls[key]
        require(abs(delta.sum() - float(row["增量"])) < 1e-6, "配对收益不一致")
        cases.append(([*key, parameter, rule, int(row.get("递补机会", 0))], delta))
    return controls, cases


def episodes(studies):
    groups = defaultdict(list)
    for study in studies:
        path = HOME / STUDIES[study] / "positions.csv"
        with path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["年"] == "2022":
                    continue
                key = (
                    int(row["研究"]),
                    float(row["规模"]),
                    int(row["入场"]),
                    int(row["高费"]),
                    int(row["退出"]),
                )
                for choice in (0, 1):
                    if row["年"] == "2026" and int(row["名单"]) != choice:
                        continue
                    groups[(*key, choice)].append(row)
    return groups


def main():
    specs = {i: read((HOME / tag).with_suffix(".json"))["design"] for i, tag in STUDIES.items()}
    controls, all_cases = {}, []
    for study, tag in STUDIES.items():
        base, cases = source(tag)
        if controls:
            require(base.keys() == controls.keys(), "对照环境不一致")
            for k in base:
                np.testing.assert_allclose(base[k], controls[k], rtol=0, atol=1e-7)
        controls = base
        all_cases.extend([([study, *key], path) for key, path in cases])
    scores = np.stack([v for _, v in all_cases], axis=1)
    records = [key for key, _ in all_cases]
    index = {tuple(k): v for k, v in all_cases}
    require(len(index) == len(all_cases), "方案标识重复")
    attributions = []
    episodes_by_case = episodes((140, 141, 142))
    for k, events in sorted(episodes_by_case.items()):
        study = k[0]
        x = specs[study]
        value = x["主窗口"] if "主窗口" in x else x["主阈值"]
        expected = index[(*k, value, 1, 0)]
        actual = paired(events)
        require(abs(sum(a[-1] for a in actual) - expected.sum()) < 1e-6, "持仓差与组合增量不一致")
        attributions.extend([*k, *v] for v in actual)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels = ["研究", "规模", "入场", "高费", "退出", "名单"]
    cols = labels + [
        "币种",
        "方向",
        "起点",
        "终点",
        "变化",
        "原笔数",
        "新笔数",
        "原净额",
        "新净额",
        "毛额差",
        "手续费差",
        "资金费差",
        "净增量",
    ]
    write_csv(OUTPUT / "pairs.csv", cols, attributions)
    fields = labels + ["参数", "规则", "递补", "净增量", "每小时增量", "改善年数"]
    years = np.stack([r.sum(axis=0) for r in np.split(scores, np.cumsum(LENGTHS)[:-1])])
    table = [scores.sum(0), scores.mean(0) / 24.0, (years > 1e-8).sum(axis=0)]
    spec = specs[142]
    thresholds = {}
    for i, (label, spans) in enumerate((("年内", LENGTHS), ("全段", (sum(LENGTHS),)))):
        for width in spec["日块"]:
            single, joint, threshold = bounds(
                scores, spans, width, spec["抽样"], spec["种子"] + width + 1000 * i, 0.95
            )
            name = label + str(width)
            thresholds[name] = threshold
            fields.extend([name + "单项下限", name + "联合下限"])
            table.extend([single, joint])
            print(name, threshold, int((joint > 0).sum()), flush=True)
    values = np.stack(table, axis=1)
    rows = [[*k, *v] for k, v in zip(records, values, strict=True)]
    write_csv(OUTPUT / "bounds.csv", fields, rows)
    passed = int((values[:, 4::2].min(1) > 0).sum())
    meta = {
        "studies": {str(i): digest(HOME / t / "proof.json") for i, t in STUDIES.items()},
        "strategy": digest(Path(__file__)),
        "resampling": digest(Path("sim/paired_resampling.py")),
        "episodes": digest(Path("sim/paired_positions.py")),
        "thresholds": thresholds,
        "profiles": len(rows),
        "joint": passed,
        "episodesCompared": len(attributions),
        "files": {f: digest(OUTPUT / f) for f in ("bounds.csv", "pairs.csv")},
    }
    frozen(OUTPUT / "proof.json", meta)
    print("共同抽样", len(rows), passed, len(attributions))


if __name__ == "__main__":
    main()
