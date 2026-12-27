from __future__ import annotations
import time
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_prepared import PARAMS
from pressure_joint_bootstrap import BANK, run
from pressure_joint_comparison import TIME, DEST as PRIOR, SPEC, N, BLOCKS, ingest
from pressure_audit import HOME, tab

KEY = "40c3fc5ed48913abd9f69c5efeee917d33b76ad5874385a261acf55e29be5c33"
PLAN = HOME / "combined-evidence-65.json"
PROFILE = read(PLAN)["design"]
OUT = HOME / "combined-evidence-65"


def records(tag):
    source = HOME / tag
    receipt = read(source / "proof.json")
    assert all(digest(source / q) == h for q, h in receipt["files"].items())
    grid = tab(source / "paths.csv")
    table = grid[(grid.高成本 == 0) & (grid.递补 == 0)]
    with np.load(source / "daily.npz", allow_pickle=False) as z:
        body = z["days"]
    assert body.shape == (len(grid), 1454)
    np.testing.assert_allclose(body.mean(1) / 24.0, grid.每小时, atol=1.0e-7, rtol=0.0)
    registry = read(HOME / (tag + ".json"))["design"]
    valid = []
    lost = []
    for (model, rule, part, flag), entries in table.groupby(["方案", "措施", "参与率", "复投"]):
        expected = registry["选项"][rule][1] if tag == "order-netting-64" else PARAMS[model][0]
        active = set(zip(entries.相位, entries.延迟, strict=True))
        all_slots = {(slot, delay) for slot in range(expected) for delay in [180, 600]}
        assert active.issubset(all_slots) and len(active) == len(entries)
        name = [tag, int(rule), int(model), float(part), int(flag), "追加"]
        if active != all_slots:
            lost.append([*name, len(active), len(all_slots)])
            continue
        net = body[entries.index]
        value = 10000.0 + net.cumsum(1) - net
        assert value.min() > 0.0
        growth = np.log1p(net / value) * 1.0e4
        np.testing.assert_allclose(growth.mean(1) / 24.0, entries.增长基点, atol=1.0e-8, rtol=0.0)
        metric = growth if flag else net
        stats = [
            len(entries),
            entries.每小时.mean(),
            entries.每小时.min(),
            entries.最大回撤.max(),
            entries.日跌幅.min(),
            entries.时跌幅.min(),
            growth.mean() / 24.0,
        ]
        valid.append([name, stats, metric.mean(0), net.mean(0)])
    return valid, lost


def append():
    basis = read(PRIOR / "basis.json")
    assert all(digest(PRIOR / k) == v for k, v in basis["files"].items())
    prior = np.load(PRIOR / "effects.npy", allow_pickle=False, mmap_mode="r")
    cases = tab(PRIOR / "index.csv")
    np.testing.assert_allclose(prior.mean(0)[cases.序号] / 24.0, cases.评价增量, atol=1.0e-8, rtol=0.0)
    existing = {}
    values = []
    for i, metric in cases.groupby("序号").复投.first().items():
        existing[identity(int(metric), prior[:, i])] = int(i)
    assert len(existing) == prior.shape[1]
    anchors = {}
    _, old, _ = ingest("impact-30")
    for name, stats, track, money, primary, secondary in old:
        if primary or secondary:
            label = "原策略" if primary else "持仓与成交过滤"
            anchors[label, 0, name[3], name[4]] = (name, stats, track, money)
    outcomes = []
    missing = []
    for tag in PROFILE["新增"]:
        valid, skip = records(tag)
        outcomes += valid
        missing += skip
        if tag == "tail-budget-51":
            for row in valid:
                name = row[0]
                if name[1] == 8:
                    anchors["三组与急跌防护", name[2], name[3], name[4]] = row
        print(tag, len(valid), len(skip), flush=True)
    entries = []
    for name, stats, track, money in outcomes:
        model, part, mode = name[2:5]
        base = [("原策略", 0), ("持仓与成交过滤", 0)]
        if model in (36, 56):
            base.append(("三组与急跌防护", model))
        for target, code in base:
            ref, benchmark, rate, cash = anchors[target, code, part, mode]
            delta = track - rate
            difference = money - cash
            key = identity(mode, delta)
            if key not in existing:
                existing[key] = len(existing)
                values.append(delta)
            place = existing[key]
            trend = [delta[TIME.year == y].mean() / 24.0 for y in range(2023, 2027)]
            nominal = [difference[TIME.year == y].mean() / 24.0 for y in range(2023, 2027)]
            limited = (
                stats[3] <= benchmark[3] + 1.0e-8
                and stats[4] >= benchmark[4] - 1.0e-8
                and stats[5] >= benchmark[5] - 1.0e-8
            )
            cut = (delta.sum() - np.sort(delta)[-10:].sum()) / 34896.0
            entries.append(
                [
                    place,
                    *name,
                    target,
                    ref[0],
                    ref[1],
                    *stats,
                    benchmark[1],
                    difference.mean() / 24.0,
                    delta.mean() / 24.0,
                    int(limited),
                    sum(t > 1.0e-9 for t in trend),
                    cut,
                    *trend,
                    *nominal,
                ]
            )
    matrix = np.column_stack((prior, np.stack(values, axis=1)))
    combined = pd.concat([cases, pd.DataFrame(entries, columns=cases.columns)], ignore_index=True)
    np.testing.assert_allclose(matrix.mean(0)[combined.序号] / 24.0, combined.评价增量, atol=1.0e-7, rtol=0.0)
    assert len(existing) == matrix.shape[1]
    return matrix, combined, missing


def identity(flag, data):
    return int(flag), sha256(np.rint(data * 1.0e6).astype(np.int64).tobytes()).hexdigest()


def main(workers):
    started = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    assert all(PROFILE[k] == SPEC[k] for k in ("随机数", "日块", "抽样"))
    evidence = read(PRIOR / "proof.json")
    assert all(digest(PRIOR / f) == v for f, v in evidence["files"].items())
    values, lines, bad = append()
    print("观测", values.shape, len(lines), len(bad), time.time() - started, flush=True)
    BANK["effect"] = values
    ids = lines.序号.to_numpy(dtype=int)
    reference = tab(PRIOR / "corrected.csv")
    draws = {}
    cutoffs = {}
    with np.load(PRIOR / "sampling.npz", allow_pickle=False) as law:
        for k in BLOCKS:
            output, stamp, threshold, distribution = run(k, workers)
            assert stamp == evidence["weights"][str(k)]
            assert np.min(distribution - law[str(k)]) >= -1.0e-7
            cutoffs[str(k)] = threshold
            draws[str(k)] = distribution
            for c, title in enumerate(["标准误", "单项下限", "单项上限", "校正下限", "调整概率"]):
                name = str(k) + "日" + title
                lines[name] = output[ids, c]
                now = lines[name].values[: len(reference)]
                prior = reference[name].values
                if c < 3:
                    np.testing.assert_allclose(now, prior, rtol=0.0, atol=1.0e-7)
                if c == 3:
                    assert np.max(now - prior) < 1.0e-7
            print("共同样本", k, threshold, time.time() - started, flush=True)
    lines["最低下界"] = lines[[str(k) + "日校正下限" for k in BLOCKS]].min(1)
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / "corrected.csv"
    write_csv(file, list(lines.columns), lines.to_numpy().tolist())
    invalid = OUT / "incomplete.csv"
    write_csv(invalid, "实验 编号 策略 参与率 复投 类别 记录数 应有数".split(), bad)
    sample = OUT / "draws.npz"
    np.savez_compressed(sample, **draws)
    series = OUT / "effects.npy"
    np.save(series, values, allow_pickle=False)
    frozen(
        OUT / "proof.json",
        dict(
            registered=KEY,
            script=digest(Path(__file__)),
            weights=evidence["weights"],
            draws=N,
            levels=cutoffs,
            shape=list(values.shape),
            rows=len(lines),
            files={f.name: digest(f) for f in (file, invalid, sample, series)},
            seconds=time.time() - started,
        ),
    )
    print("结束", values.shape, len(lines), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
