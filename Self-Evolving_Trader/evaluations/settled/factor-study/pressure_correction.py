from __future__ import annotations
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_bank import DIR, KEY

DATA = {}
STATE = {}


def bootstrap(job):
    block, rep = job
    rng = np.random.default_rng(1798387434 + block * 120 + rep)
    values = DATA[block]
    output = np.zeros((440, values[0][0].shape[1]))
    horizon = 0
    for core, last, length in values:
        m, r = divmod(length, block)
        horizon += length
        for x in range(m):
            index = rng.integers(length, size=len(output))
            output += core[index]
        if r:
            idx = rng.integers(length, size=len(output))
            output += last[idx]
    return block, rep, output / (24 * horizon)


def grouped(raw, year):
    for block in (7, 28, 90):
        slots = []
        for t in (2023, 2024, 2025, 2026):
            subset = raw[year == t]
            size = len(subset)
            cum = np.vstack((np.zeros_like(subset[:1]), np.vstack((subset, subset[:block])).cumsum(0)))
            rem = size % block
            core = cum[block : block + size] - cum[:size]
            last = cum[rem : rem + size] - cum[:size]
            slots.append((core, last, size))
        DATA[block] = slots


def corrected(paths, mean):
    sigma = paths.std(0, ddof=1)
    valid = sigma > 1e-10
    t = np.zeros_like(paths)
    t[:, valid] = (mean[valid] - paths[:, valid]) / sigma[valid]
    max_t = np.max(t, axis=1)
    cut = np.quantile(max_t, 0.95)
    low = mean - cut * sigma
    bound = np.quantile(paths, [0.025, 0.975], axis=0)
    probability = np.full(len(mean), 1.0)
    limit = np.sort(max_t)
    probability[valid] = (
        1 + len(limit) - np.searchsorted(limit, mean[valid] / sigma[valid], side="left")
    ) / (1 + len(limit))
    return np.column_stack((bound.T, low, probability, sigma)), cut


def audit(workers):
    start = time.time()
    bank = DIR / "bank"
    receipt = read(bank / "proof.json")
    assert receipt["config"] == KEY and all(digest(bank / n) == v for n, v in receipt["files"].items())
    listing = tab(bank / "family.csv")
    with np.load(bank / "positions.npz", allow_pickle=False) as z:
        gross = z["raw"]
        alt = z["alt"]
        year = z["year"]
    assert gross.shape == (len(listing), 12, len(year))
    controls = {
        i: listing.index[(listing.试验 == "phase-01") & (listing.复投 == i) & (listing.版本 == 0)][0]
        for i in (0, 1)
    }
    base = np.array([controls[flag] for flag in listing.复投])
    daily = gross.mean(1)
    difference = (daily - daily[base]).T
    contribution = difference.mean(0) / 24.0
    grouped(difference, year)
    batches = {}
    jobs = [(size, trial) for size in (28, 7, 90) for trial in range(16)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(bootstrap, job) for job in jobs]):
            group, rep, value = future.result()
            batches[group, rep] = value
    limits = {}
    tvalues = {}
    for block in (7, 28, 90):
        paths = np.vstack([batches.pop((block, r)) for r in range(16)])
        limits[block], cut = corrected(paths, contribution)
        tvalues[str(block)] = float(cut)
    source = {
        q: tab(HOME / q / "evaluation/comparison.csv").set_index(["复投", "版本"])
        for q in listing.试验.unique()
    }
    titles = "试验 复投 版本 方法 每小时 增量 最大回撤 最差日 最差小时 去LAB四年增量 改善年 去增量前十天 改善路径 低延迟增量 高延迟增量 去任意一年最低增量 末两年增量 首两年增量 方向内通过"
    extra = ["下限", "上限", "全体修正下限", "调整后概率", "标准误"]
    headings = titles.split() + [f"{k}日{name}" for k in (7, 28, 90) for name in extra]
    rows = []
    for i, key in enumerate(listing.itertuples()):
        flag = key.复投
        result = source[key.试验].loc[(flag, key.版本)]
        diff = contribution[i]
        assert abs(diff - result.增量) < 1.0e-8
        before = base[i]
        brief = alt[i].mean(0) - alt[before].mean(0)
        omitted = (brief.sum() + difference[year < 2026, i].sum()) / 34896.0
        assert abs(omitted - result.递补后四年增量) < 1.0e-8
        minimum = min(difference[year != yr, i].mean() / 24.0 for yr in range(2023, 2027))

        row = [
            key.试验,
            flag,
            key.版本,
            key.方法,
            result.每小时,
            diff,
            result.最大回撤,
            result.最差日,
            result.最差小时,
            omitted,
            int(result.改善年),
            result.剔除增量最大的十天,
            int(result.改善路径),
            result.延迟180增量,
            result.延迟600增量,
            minimum,
            result.后两年增量,
            difference[year < 2025, i].mean() / 24.0,
            int(result.通过收益风险筛选),
        ]
        for block in (7, 28, 90):
            row.extend(limits[block][i])
        rows.append([round(float(v), 10) if isinstance(v, (float, np.floating)) else v for v in row])
    DEST = DIR / "inference"
    DEST.mkdir(exist_ok=True, parents=True)
    table = DEST / "adjusted.csv"
    write_csv(table, headings, rows)
    frozen(
        DEST / "method.json",
        dict(
            code=digest(Path(__file__)),
            bank=digest(bank / "proof.json"),
            tests=len(rows),
            elapsed=time.time() - start,
            workers=workers,
            replications=7040,
            critical=tvalues,
            hash=digest(table),
            basis="按每个交易日对六个起点和两档延迟求均值。按年度独立循环分块，同一日期的所有候选使用共同重采样索引，校正固定和复投以及全部已完成的四年候选。仅限历史研究。",
        ),
    )
    final = tab(table)
    for i in (0, 1):
        frame = final[(final.复投 == i) & (final.方向内通过 == 1)]
        print(
            "兼顾收益和既定风险",
            i,
            len(frame),
            "各下界为正",
            len(
                frame[
                    (frame["7日全体修正下限"] > 0)
                    & (frame["28日全体修正下限"] > 0)
                    & (frame["90日全体修正下限"] > 0)
                ]
            ),
            flush=True,
        )
    print("汇总完成", len(rows), time.time() - start, tvalues)


if __name__ == "__main__":
    audit(int(sys.argv[1]))
