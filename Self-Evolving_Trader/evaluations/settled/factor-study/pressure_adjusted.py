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
import pandas as pd
import hashlib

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


KEY = "718b6d7bc5a7a5f030d09b55bec8e677eab97b67ac2faa7734ccc7917ba0330a"
PLAN = HOME / "full-check-02.json"
DIR = HOME / "full-check-02"
TAGS = read(PLAN)["design"]["总体"]


def ingest(tag):
    source = HOME / tag
    proof = read(source / "evidence.json")
    assert all(digest(source / n) == v for n, v in proof["tables"].items())
    portfolio = tab(source / "paths.csv")
    total = portfolio[(portfolio.仓位上限 == 10000) & (portfolio.连续 == 1)]
    assert len(total) == total.编号.nunique() * 144
    with np.load(source / "daily.npz") as f:
        days = f["days"]
    assert days.shape == (len(portfolio), 1454)
    np.testing.assert_allclose(days.mean(1) / 24.0, portfolio.每小时, rtol=0.0, atol=1e-8)
    contents = []
    for (i, invest), part in total.groupby(["编号", "复投"]):
        paths = part[part.费用 == "压力"]
        annual = paths[paths.递补 == 0].sort_values(["起点", "延迟"])
        replaced = paths[paths.递补 == 1].sort_values(["起点", "延迟"])
        assert len(annual) == len(replaced) == 12
        for force in (annual, replaced):
            assert len(force.groupby(["起点", "延迟"])) == 12
        raw = days[annual.index]
        edge = days[replaced.index]
        pre = 10000.0 + np.cumsum(raw, axis=1) - raw
        assert pre.min() > 0
        rate = np.log1p(raw / pre) * 1e4
        regular = part[(part.递补 == 0) & (part.费用 == "常规")]
        stress = part[(part.递补 == 0) & (part.费用 == "高成本")]
        assert len(regular) == len(stress) == 12
        summary = [
            annual.每小时.mean(),
            annual.每小时.min(),
            annual.最大回撤.max(),
            annual.最差日收益率.min(),
            annual.最差小时收益率.min(),
            rate.mean() / 24.0,
            annual.平均持仓.mean(),
            regular.每小时.mean(),
            stress.每小时.mean(),
            replaced.每小时.mean(),
        ]
        data = rate if invest else raw
        ident = hashlib.sha256(np.round(np.stack([raw, edge]), 7).tobytes()).hexdigest()
        alias = (
            annual.来自试验.iloc[0]
            if tag != "matched-18"
            else annual.来自试验.iloc[0] + " #" + str(annual.策略.iloc[0])
        )
        contents.append(([tag, int(i), int(invest), alias], summary, np.stack([data, raw]), ident))
    return tag, contents


def main(n):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    begin = time.time()
    tables = {}
    with ProcessPoolExecutor(max_workers=min(5, n), mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(ingest, k) for k in TAGS]):
            key, contents = f.result()
            tables[key] = contents
            print(key, len(contents), flush=True)
    population = []
    names = []
    costs = []
    unique = {}
    copies = []
    reference = {}
    for tag in TAGS:
        for ids, weights, value, checksum in tables[tag]:
            key = ids[2], checksum
            if key not in unique:
                unique[key] = len(population)
                population.append(value)
                names.append(ids)
                costs.append(weights)
            old = unique[key]
            assert np.max(abs(population[old] - value)) < 1.0e-5
            copies.append([*ids, *names[old][:3], checksum])
            if ids[1] == 0:
                if ids[2] in reference:
                    np.testing.assert_allclose(population[reference[ids[2]]], value, atol=1.0e-6, rtol=0.0)
                reference[ids[2]] = old
    before = np.array([reference[k[2]] for k in names])
    values = np.stack(population)
    days = values[:, 0]
    gap = days - days[before]
    delta = gap.mean(1).T
    cash = values[:, 1].mean(1)
    extra = cash - cash[before]
    dates = pd.date_range("2023-01-01", "2026-12-24", freq="D")
    yr = dates.year.to_numpy()
    grouped(delta, yr)
    print("共同日期", len(dates), "选择集合", len(names), "别名", len(copies), flush=True)
    draws = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(bootstrap, (k, i)) for k in (7, 28, 90) for i in range(24)]):
            rate, trial, sample = f.result()
            draws[rate, trial] = sample
    limits = {}
    critical = {}
    avg = delta.mean(0) / 24.0
    for k in (7, 28, 90):
        samples = np.vstack([draws.pop((k, i)) for i in range(24)])
        limits[k], critical[str(k)] = corrected(samples, avg)
    summary = []
    blocks = []
    masks = [dates.to_period("Q") == period for period in dates.to_period("Q").unique()]
    totals = np.asarray(costs)
    for i, data in enumerate(names):
        now = delta[:, i]
        amount = extra[i]
        eliminated = []
        changes = []
        for ix, m in enumerate(masks):
            blocks.append(
                [*data, str(dates[m][0])[:7], cash[i, m].sum(), amount[m].sum(), now[m].mean() / 24.0]
            )
            eliminated.append(now[~m].mean() / 24.0)
        for y in range(2023, 2027):
            changes.append(now[yr == y].mean() / 24.0)
        low = min(now[yr != y].mean() / 24.0 for y in range(2023, 2027))
        days_removed = (now.sum() - np.sort(now)[-10:].sum()) / 34896.0
        competitor = costs[before[i]]
        healthy = (
            costs[i][2] <= competitor[2] and costs[i][3] >= competitor[3] and costs[i][4] >= competitor[4]
        )
        line = [
            *data,
            *costs[i],
            *list((totals[i] - totals[before[i]])[[0, 7, 8, 9]]),
            avg[i],
            int(healthy),
            int(sum(q > 0 for q in changes)),
            int(np.sum(gap[i].mean(1) > 1.0e-8)),
            days_removed,
            min(eliminated),
            low,
            *changes,
        ]
        for k in (7, 28, 90):
            line.extend(limits[k][i])
        summary.append(line)
    columns = "实验 编号 复投 方案"
    titles = (
        columns
        + " 每小时 最小每小时 最大回撤 最差日百分比 最差小时百分比 几何每小时基点 平均持仓 常规每小时 高成本每小时 递补每小时 每小时增量 常规增量 高成本增量 递补增量 评价增量 未提高三项风险 改善年 改善路径 剔除前十日 最低去季均值 最低去年均值 增量2023 增量2024 增量2025 增量2026"
    )
    labels = titles.split() + [
        str(n) + "日" + s for n in (7, 28, 90) for s in ("下限", "上限", "校正下限", "调整概率", "标准误")
    ]
    DIR.mkdir(exist_ok=True, parents=True)
    files = {}
    for stem, heads, rows in [
        ("adjusted", labels, summary),
        ("quarter", (columns + " 期间 净损益 金额增量 评价增量").split(), blocks),
        ("linked", (columns + " 首次实验 首次编号 资金组 日度摘要").split(), copies),
    ]:
        f = DIR / (stem + ".csv")
        assert all(len(row) == len(heads) for row in rows)
        write_csv(
            f,
            heads,
            [
                [round(float(v), 10) if isinstance(v, (float, np.floating)) else v for v in row]
                for row in rows
            ],
        )
        files[f.name] = digest(f)
    matched = tab(DIR / "adjusted.csv")
    frozen(
        DIR / "index.json",
        dict(
            locked=KEY,
            source=digest(Path(__file__)),
            tables=files,
            total=len(copies),
            paths=len(names),
            days=len(dates),
            critical=critical,
            repeats=10560,
            elapsed=time.time() - begin,
            units={"0": "USDT每小时", "1": "连续复投每小时对数收益基点"},
        ),
    )
    for invest in (0, 1):
        t = matched[matched.复投 == invest]
        stable = t[[f"{x}日校正下限" for x in (7, 28, 90)]].min(1) > 0.0
        print(invest, len(t), int(stable.sum()), int((stable & (t.未提高三项风险 == 1)).sum()))


if __name__ == "__main__":
    main(int(sys.argv[1]))
