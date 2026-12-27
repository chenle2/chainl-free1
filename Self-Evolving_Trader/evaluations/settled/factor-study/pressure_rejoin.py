from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_exit import open_inputs, CACHED
from pressure_exposure_states import INPUT
from sim.position_signals import standardized
from numba import njit
from pressure_exit_engine import run_year, FailedFill

DIR = HOME / "restore-22"
PLAN = HOME / "restore-22.json"
KEY = "2b2daf0968725c50fe1ca2b76eaa7bc5c604592558ebf7c08617c849284a5de8"
SPEC = read(PLAN)["design"]
RATES = {"常规": [5.0, 1.0], "压力": [7.5, 2.0], "高成本": [10.0, 3.0]}
OUTPUT = HOME / "relative-21"
PROFILES = [(0, 10000), (1, 10000)]
HEADER = "编号 来自试验 策略 费用 复投 仓位上限 起点 延迟 连续 递补"
NAMES = SPEC["名称"]
VALUES = SPEC["参数"]
CHOICES = list(zip(NAMES, range(len(NAMES))))
BASE = [0, 4, 5, 8, 9, 10]
PARENTS = {0: 0, 1: 1, 2: 3, 3: 4, 4: 5, 5: 9, 19: 33, 33: 45, 47: 57}
LIMIT = [0.005] + [0.02] * (len(NAMES) - 1)
GOLD = {}


def verify():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    check = read(OUTPUT / "evidence.json")
    assert all(digest(OUTPUT / p) == v for p, v in check["tables"].items())
    values = tab(OUTPUT / "paths.csv")
    with np.load(OUTPUT / "daily.npz") as z:
        net = z["days"]
    for i, r in values[(values.仓位上限 == 10000) & (values.编号.isin(PARENTS.values()))].iterrows():
        GOLD[int(r.编号), r.费用, int(r.复投), int(r.起点), int(r.延迟), int(r.连续), int(r.递补)] = net[
            i
        ].copy()
    assert len(GOLD) == len(PARENTS) * 3 * 12 * 2 * 2 * 2


@njit(cache=True)
def apply(w, spans, z, valid, policy):
    output = w.copy()
    for month in range(12):
        a = spans[month, 0]
        b = spans[month, 1]
        for i in range(6):
            for col in range(20):
                previous = 0.0
                count = 0
                block = False
                hits = 0
                for t in range(a + i, b, 6):
                    current = w[t, col]
                    sign = 1.0 if current > 0 else -1.0
                    value = z[t, col] * sign
                    start = current * previous <= 0
                    previous = current
                    if start:
                        count = 0
                        hits = 0
                        block = valid[t, col] and value < -0.75
                        if block and policy in (9, 10):
                            back = 3 if policy == 9 else 6
                            if t - a < back - 1:
                                block = False
                            else:
                                total = 0.0
                                for h in range(t - back + 1, t + 1):
                                    if not valid[h, col]:
                                        block = False
                                    total += sign * z[h, col]
                                block = block and total < -0.75 * back
                    else:
                        count += 1
                    if not block:
                        continue
                    if policy in (1, 2, 3):
                        block = count < (1 if policy == 1 else 2 if policy == 2 else 4)
                    elif policy in (4, 5, 6, 7, 8, 13):
                        cutoff = -0.5 if policy in (4, 8) else 0.5 if policy == 6 else 0.0
                        hits = hits + 1 if valid[t, col] and value >= cutoff else 0
                        if hits >= (2 if policy in (7, 8) else 1):
                            block = False
                            if policy == 13:
                                output[t, col] = 0.5 * current
                    elif policy == 11:
                        if valid[t, col] and value >= -0.75:
                            block = False
                    elif policy == 12 and count > 0:
                        output[t, col] = current * 0.5
                        continue
                    if block:
                        output[t, col] = 0.0
    return output


def signal(key):
    open_inputs(key)
    src, values, liquid = CACHED[key]
    orig = values[BASE]
    file = INPUT / f"context-{key[0]}-{key[1]}.npz"
    assert digest(file) == read(INPUT / "summary.json")["files"][file.name]
    with np.load(file, allow_pickle=False) as watched:
        assert np.array_equal(src.clock, watched["clock"])
        state = watched["state"]
        gap = state[:, :, 5] - state[:, :, 6]
        valid = np.isfinite(gap)
        z = standardized(gap)
    final = [orig[i] for i in (0, 1, 3, 4, 5)]
    for k, (idx, name) in enumerate(VALUES):
        policy = k % 14
        assert name == VALUES[policy][1]
        out = apply(orig[idx], src.spans, z, valid, policy)
        assert (abs(out) <= abs(orig[idx]) + 1.0e-9).all()
        final.append(out)
    CACHED[key] = src, np.stack(final), liquid


def measure(idx, fee, p, lag, wealth, limit, capital, key):
    src, proposal, liquid = CACHED[key]
    commission, slip = RATES[fee]
    market = [capital, limit, wealth, commission, slip, 4.0, 0.05, LIMIT[idx]]
    return run_year(src, proposal[idx], np.arange(len(src.clock)) % 6 == p, lag, market, False, 7, 6, liquid)[
        :2
    ]


def run(task):
    idx, fee, p = task
    tag, arm = CHOICES[idx]
    totals = []
    failures = []
    reviews = []
    references = []
    cashflows = []
    for lag in (180, 600):
        for wealth, limit in PROFILES:
            header = [idx, tag, arm, fee, wealth, limit, p, lag]
            reference = {}
            for continuity in (0, 1):
                capital = 10000.0
                prior = None
                archive = []
                periods = []
                for y, o in CASES:
                    if o:
                        capital = prior
                    elif y == 2026:
                        prior = capital
                    if not continuity:
                        capital = 10000.0
                    if capital is None:
                        failures.append([*header, continuity, o, y, "较早月份未完成"])
                        continue
                    if not continuity and y < 2026 and len(archive) < (y - 2023):
                        continue
                    try:
                        if continuity and capital == 10000.0 and (y, o) in reference:
                            stats, curve = reference[y, o]
                        else:
                            stats, curve = measure(idx, fee, p, lag, wealth, limit, capital, (y, o))
                    except FailedFill as exc:
                        failures.append([*header, continuity, o, y, str(exc)])
                        capital = None
                        continue
                    if not continuity:
                        reference[y, o] = (stats, curve)
                    if y < 2026:
                        archive.append(curve)
                        periods.append(stats)
                    accounting = capital + curve.sum()
                    reviews.append([*header, continuity, o, y, capital, accounting, *stats[:16]])
                    capital = accounting
                    if y < 2026 or len(archive) != 3:
                        continue
                    amounts = np.concatenate([*archive, curve])
                    days = amounts.reshape(-1, 24).sum(1)
                    assert len(days) == 1454
                    metrics = [*periods, stats]
                    principal = 10000.0
                    anchors = []
                    drawdown = 0.0
                    minimum = 1.0e20
                    worst_money = 0.0
                    for segment in [*archive, curve]:
                        nav = principal + np.r_[0.0, segment.cumsum()]
                        assert nav.min() > 0.0
                        peak = np.maximum.accumulate(nav)
                        drawdown = max(drawdown, 100.0 * np.max(1.0 - nav / peak))
                        worst_money = max(worst_money, float(np.max(peak - nav)))
                        minimum = min(minimum, nav.min())
                        anchors.append(nav[:-1])
                        if continuity:
                            principal = nav[-1]
                    before = np.concatenate(anchors)
                    changes = amounts / before
                    if continuity:
                        assert abs(before[-1] + amounts[-1] - 10000.0 - amounts.sum()) < 1.0e-5
                    if idx in PARENTS:
                        original = GOLD[PARENTS[idx], fee, wealth, p, lag, continuity, o]
                        np.testing.assert_allclose(days, original, atol=1.0e-5, rtol=0.0)
                        references.append(
                            [*header, continuity, o, len(days), float(abs(days - original).max())]
                        )
                    contributions = [sum(r[k] for r in metrics) for k in (7, 8, 10, 11, 12, 15)]
                    equiv = np.mean(np.log1p(changes)) * 10000.0
                    perday = days / before[::24]
                    totals.append(
                        [
                            *header,
                            continuity,
                            o,
                            amounts.sum(),
                            amounts.mean(),
                            drawdown,
                            worst_money,
                            minimum,
                            days.min(),
                            amounts.min(),
                            perday.min() * 100.0,
                            changes.min() * 100.0,
                            equiv,
                            100.0 * np.expm1(equiv * 24 / 10000.0),
                            float(np.sort(perday)[:73].mean() * 100.0),
                            sum(r[9] * r[0] for r in metrics) / len(amounts),
                            max(r[14] for r in metrics),
                            *contributions,
                        ]
                    )
                    cashflows.append(days)
    return totals, failures, reviews, references, cashflows


def main(n):
    verify()
    start = time.time()
    for case in CASES:
        signal(case)
    jobs = [(i, k, p) for i in range(len(CHOICES)) for k in RATES for p in range(6)]
    results = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(run, j): j for j in jobs}
        for f in as_completed(active):
            results[active[f]] = f.result()
            if len(results) % 24 == 0:
                print(len(results), flush=True)
    totals, failures, reviews, references, cashflows = (
        [row for key in jobs for row in results[key][i]] for i in range(5)
    )
    assert len(references) == len(GOLD) and len(totals) == len(cashflows)
    DIR.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for label, cols, rows in [
        (
            "paths",
            "净收益 每小时 最大回撤 最大回撤额 最低权益 最差日 最差小时 最差日收益率 最差小时收益率 每小时对数收益基点 几何日均百分比 最差百分之五日均 平均持仓 最大占权益 成交支出 资金费 成交数 部分 未成交 超额小时",
            totals,
        ),
        ("shortfalls", "年 原因", failures),
        (
            "annual",
            "年 起始权益 结束权益 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 成交支出 资金费 平均持仓 成交数 部分 未成交 未成交额 高占比 超额小时",
            reviews,
        ),
        ("checks", "日数 最大逐日偏差", references),
    ]:
        fields = (HEADER + " " + cols).split()
        assert all(len(c) == len(fields) for c in rows)
        f = DIR / (label + ".csv")
        write_csv(f, fields, rows)
        outputs[f.name] = digest(f)
    f = DIR / "daily.npz"
    np.savez_compressed(f, days=np.stack(cashflows))
    outputs[f.name] = digest(f)
    frozen(
        DIR / "evidence.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            path_count=len(totals),
            maximum=len(CHOICES) * 3 * 2 * 12 * 2 * 2,
            annual_count=len(reviews),
            errors=len(failures),
            control_count=len(references),
            tables=outputs,
            time=time.time() - start,
        ),
    )
    print(
        "年度",
        len(reviews),
        len(failures),
        "四年汇总",
        len(totals),
        "交叉核对",
        len(references),
        "秒",
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
