from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_absolute import TIME, circular, draw
from pilot_margin import setup, simulate, DEST as MARGIN

DEST = HOME / "pilot-inference-117"
PLAN = DEST.with_suffix(".json")
KEY = "24e51f1ebe70f9c61a7b0402f0bedb2ffd5728888a6ccc245415ff6a249e3cff"
RULE = read(PLAN)["design"]
WALLET = RULE["初始"]
CLOCK = TIME.to_numpy(dtype="datetime64[s]").astype("int64")
CHANNEL = {}


def margin_paths(job):
    history = (80.0, -1, 80.0, False)
    values = []
    output = []
    audit = []
    for y, o in ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
        path, error = simulate((y, o), job, *history)
        assert not error
        current, record, levels = path
        prior = CHANNEL[(*job, y, o)]
        np.testing.assert_allclose(record[:12], prior[:12], atol=1.0e-7, rtol=0.0)
        audit.append([*job, y, o, max(abs(np.array(record[:12]) - prior[:12]))])
        sample = levels[1439::1440]
        assert not np.isnan(sample).any(), (job, y, o)
        daily = np.diff(np.r_[history[0], sample])
        if y < 2026:
            history = current
            values.append(daily)
        else:
            merged = np.concatenate([*values, daily])
            assert len(merged) == len(TIME) and abs(merged.sum() + WALLET - current[0]) < 1.0e-7
            output.append(merged)
    return job, output, audit


def checked(name, file):
    folder = HOME / name
    ref = read(folder / "proof.json")
    assert digest(folder / file) == ref["files"][file]
    return tab(folder / file)


def from_archive():
    rows = []
    for tag, label in [("micro-budget-108", 108), ("sparse-pilot-111", 111)]:
        data = checked(tag, "daily.csv")
        profiles = checked(tag, "profiles.csv")
        index = list(profiles.columns[:5])
        archive = {key: v for key, v in data.groupby(index)}
        for line in profiles.itertuples(index=False):
            group = archive[tuple(line[:5])]
            body = group[
                ((group.年 >= 2023) & (group.年 < 2026)) | ((group.年 == 2026) & (group.递补 == line.递补))
            ].sort_values("日期")
            np.testing.assert_array_equal(body.日期, CLOCK)
            series = body.净收益.to_numpy()
            assert abs(series.sum() - line.净收益) < 1.0e-6
            rows.append(
                (
                    [
                        label,
                        line.方式,
                        1.0,
                        1.0,
                        1.0,
                        line.进场分钟,
                        line.高费用,
                        line.退出等待,
                        line.递补,
                        0.0,
                        int(line.逐仓不足 == 0),
                        line.分钟回撤,
                        line.最大日损,
                    ],
                    series,
                )
            )
    asset = checked("slow-spot-113", "history.csv")
    profile = checked("slow-spot-113", "profiles.csv")
    records = {key: g for key, g in asset.groupby(list(profile.columns[:5]))}
    for line in profile[profile.时段 == "四年"].itertuples(index=False):
        daily = records[tuple(line[:5])].sort_values("时间")
        np.testing.assert_array_equal(daily.时间, CLOCK)
        series = (daily.期末 - daily.期初).to_numpy()
        assert abs(series.sum() - line.净额) < 1.0e-6
        rows.append(
            (
                [
                    113,
                    line.方案,
                    1.0,
                    1.0,
                    1.0,
                    line.延迟,
                    line.高成本,
                    1,
                    0,
                    line.止损,
                    1,
                    line.回撤,
                    line.当日最大亏损,
                ],
                series,
            )
        )
    return rows


def build(n):
    setup()
    old = from_archive()
    profiles = checked(MARGIN.name, "profiles.csv")
    annual = checked(MARGIN.name, "annual.csv")
    for line in annual[annual.年 >= 2023].itertuples(index=False):
        CHANNEL[tuple(line[:8])] = np.array(line[8:20], dtype=float)
    keys = sorted(set(k[:6] for k in CHANNEL))
    archive = {}
    checks = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = [pool.submit(margin_paths, job) for job in keys]
        for i, f in enumerate(as_completed(pending)):
            name, days, audit = f.result()
            archive[name] = days
            checks.extend(audit)
            if (i + 1) % 200 == 0:
                print("独立日序列", i + 1, flush=True)
    for line in profiles.itertuples(index=False):
        series = archive[tuple(line[:6])][line.递补]
        assert abs(series.sum() - line.净收益) < 1.0e-7
        old.append(([115, 2, *line[:7], 0.06, int(line.压力050 == 0), line.回撤, line.最大日损], series))
    return old, checks


def inspect(rows):
    unique = {}
    included = []
    data = []
    for identity, curve in rows:
        if not identity[10]:
            continue
        key = np.rint(curve * 1.0e8).astype(np.int64).tobytes()
        if key not in unique:
            unique[key] = len(included)
            included.append(curve)
        idx = unique[key]
        np.testing.assert_allclose(curve, included[idx], rtol=0.0, atol=1.0e-8)
        data.append([idx, *identity])
    return np.stack(included, axis=1), data


def evidence(curves):
    center = curves.mean(0) / 24.0
    days = TIME.to_period("M")
    month = np.stack([curves[days == d].sum(0) for d in days.unique()])
    rolling = np.cumsum(np.vstack([np.zeros(len(center)), curves]), axis=0)
    maxmonth = month.max(0)
    drop = curves.sum(0) - np.partition(curves, -10, axis=0)[-10:].sum(0)
    table = [
        curves.sum(0),
        center,
        (month > 0.0).sum(0),
        month.min(0),
        (rolling[30:] - rolling[:-30]).min(0),
        drop,
        curves.sum(0) - maxmonth,
    ]
    columns = "净收益 每小时 正月数 最差月 最差30天 去十日 去最好月".split()
    thresholds = {}
    for branch in ("年内", "全段"):
        for width in RULE["日块"]:
            name = branch + str(width)
            weights = draw(width) if branch == "年内" else circular(width)
            assert weights.shape == (RULE["抽样"], len(TIME))
            values = (weights.astype(np.float64) / 34896.0) @ curves
            se = values.std(axis=0, ddof=1)
            mask = se > 1.0e-12
            assert mask.all()
            basic = (values - center) / se
            common = basic.max(1)
            level = float(np.quantile(common, 0.95))
            thresholds[name] = level
            table.extend([se, center - np.quantile(basic, 0.95, axis=0) * se, center - level * se])
            columns.extend([name + "标准误", name + "单项下限", name + "校正下限"])
            print(name, level, flush=True)
    return np.stack(table, axis=1), columns, thresholds


def main(n):
    start = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    assert 1 <= n <= 28
    DEST.mkdir(exist_ok=True, parents=True)
    rows, checks = build(n)
    data, labels = inspect(rows)
    print("完整日序列", len(rows), len(labels), data.shape, time.time() - start, flush=True)
    stats, head, levels = evidence(data)
    f = DEST / "performance.csv"
    table = [[*line, *stats[line[0]]] for line in labels]
    header = (
        "索引 实验 方案 名义倍数 逐仓倍数 日损倍数 进场 高费用 退出延迟 递补 止损 满足保证金 回撤 最大日损".split()
        + head
    )
    assert all(len(line) == len(header) for line in table)
    write_csv(f, header, table)
    report = DEST / "verified.csv"
    write_csv(report, "名义倍数 逐仓倍数 日损倍数 进场 高费用 退出延迟 年 递补 差异".split(), checks)
    archive = DEST / "samples.npz"
    np.savez_compressed(archive, series=data, times=CLOCK)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            levels=levels,
            total=len(rows),
            selected=len(labels),
            distinct=data.shape[1],
            files={z.name: digest(z) for z in (f, report, archive)},
            seconds=time.time() - start,
        ),
    )
    print("收录", len(rows), len(labels), len(checks), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
