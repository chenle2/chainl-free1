from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pilot_joint_feedback as prior
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

ROOT = HOME / "expanded-audit-158"
PLAN = ROOT.with_suffix(".json")
KEY = "6cf01889e299f079bca25b73f5f553408908b55a60330714fd26c9c16517514e"
BENCHMARK = {}


def additional(index, folder):
    checkpoint = read(folder / "proof.json")
    require(checkpoint["plan"] == digest(folder.with_suffix(".json")), "方案变化")
    require(all(digest(folder / k) == v for k, v in checkpoint["files"].items()), "输出变化")
    with (folder / "profiles.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(folder / "daily.npz", allow_pickle=False) as z:
        data = z["pnl"]
    require(len(rows) == len(data), "日收益与账户数量不同")
    baselines = {}
    for r, values in zip(rows, data, strict=True):
        size = float(r["规模"])
        env = int(r["环境"]) if index == 157 else int(r["高费"])
        wait = int(r["等待"] if index == 157 else r["退出"])
        shared = (int(r["入场"]), env, wait, int(r["名单"]))
        job = (index, size, *shared)
        curve = values[1] if index == 154 else values
        require(curve.shape == (1454,) and abs(curve.sum() - float(r["净收益"])) < 1e-6, "日收益未核平")
        if index in (153, 154):
            cut = float(r["止损距离"])
            if index == 153:
                arm = int(r["策略"])
                if arm == 0:
                    baselines[job, cut] = values
                if size == 2 and cut == 0.06 and arm == 2:
                    BENCHMARK[shared] = curve
    for r, values in zip(rows, data, strict=True):
        size = float(r["规模"])
        env = int(r["环境"]) if index == 157 else int(r["高费"])
        wait = int(r["等待"] if index == 157 else r["退出"])
        shared = (int(r["入场"]), env, wait, int(r["名单"]))
        job = (index, size, *shared)
        if index in (153, 154):
            cut = float(r["止损距离"])
            arm = int(r["策略"]) if index == 153 else 2
            budget = 0.8 if index == 153 else float(r["预算"])
            current = values if index == 153 else values[1]
            original = baselines[job, cut] if index == 153 else values[0]
            group = current - original
            anchor = current - BENCHMARK[shared]
            require(abs(group.sum() - float(r["相对同组净增量"])) < 1e-6, "同规模对照不符")
            require(abs(anchor.sum() - float(r["相对参考净增量"])) < 1e-6, "固定参考不符")
            if arm:
                yield [*job, cut, arm, budget, "同规模同止损"], group
            if not (size == 2 and cut == 0.06 and arm == 2 and index == 153):
                yield [*job, cut, arm, budget, "2倍6%参考"], anchor
            continue
        if index == 155:
            parameter = float(r["分钟"])
            arm = int(r["规则"])
            extra = 0.0
        else:
            parameter = float(r["门槛"]) if index == 156 else 0.15
            arm = int(r["宽限"])
            extra = float(r["止损距离"])
        if arm == 0:
            baselines[job] = values
            continue
        delta = values - baselines[job]
        require(abs(delta.sum() - float(r["增量"])) < 1e-6, "持有对照不符")
        yield [*job, parameter, arm, extra, "原持仓"], delta


def cases():
    plan = read(PLAN)["design"]
    for index, slug in plan["原始"].items():
        for key, curve in prior.trials(int(index), HOME / slug):
            yield [*key, "同规模原版"], curve
    for name in plan["新增"]:
        i = int(name[-3:])
        if i in (151, 152):
            for key, curve in prior.trials(i, HOME / name):
                yield [*key, "同规模原版"], curve
        else:
            yield from additional(i, HOME / name)


def main(workers):
    require(
        KEY == digest(PLAN) and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "输入文件变化",
    )
    output = ROOT / "proof.json"
    if output.exists():
        receipt = read(output)
        require(receipt["plan"] == KEY and receipt["code"] == digest(Path(__file__)), "版本变化")
        require(receipt["files"]["bounds.csv"] == digest(ROOT / "bounds.csv"), "结果变化")
        print("已核验", ROOT)
        return
    keys, unique, ids = [], {}, []
    for key, values in cases():
        sig = sha256(values.tobytes()).digest()
        ids.append(unique.setdefault(sig, (len(unique), values))[0])
        keys.append(key)
    require(len({tuple(k) for k in keys}) == len(keys), "重复方案")
    prior.RAW = np.stack([v[1] for v in unique.values()], axis=1)
    spec = prior.SPEC
    jobs = [
        (name, length, n, spec["种子"] + n + 1000 * i)
        for i, (name, length) in enumerate((("年内", spec["每年天数"]), ("全段", [1454])))
        for n in spec["日块"]
    ]
    print("不同路径", len(unique), len(keys), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        samples = list(pool.map(prior.sample, jobs))
    fields = [
        "研究",
        "规模",
        "入场",
        "环境",
        "退出",
        "名单",
        "参数",
        "规则",
        "附加条件",
        "对照",
        "净增量",
        "时均增量",
        "去五日",
    ]
    gain = prior.RAW.sum(axis=0)
    columns = [gain, gain / 34896, gain - np.maximum(0, np.partition(prior.RAW, -5, axis=0)[-5:]).sum(0)]
    levels = {}
    for name, single, joint, level in samples:
        columns.extend([single, joint])
        fields.extend([name + "单项下限", name + "联合下限"])
        levels[name] = level
    values = np.stack(columns, axis=1)[ids]
    positive = values[:, 4::2].min(axis=1) > 0
    rows = [[*key, *item] for key, item in zip(keys, values, strict=True)]
    ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(ROOT / "bounds.csv", fields, rows)
    receipt = {
        "plan": KEY,
        "code": digest(Path(__file__)),
        "tested": len(keys),
        "distinct": len(unique),
        "joint": int(positive.sum()),
        "levels": levels,
        "files": {"bounds.csv": digest(ROOT / "bounds.csv")},
    }
    frozen(output, receipt)
    print("联合通过", receipt["joint"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
