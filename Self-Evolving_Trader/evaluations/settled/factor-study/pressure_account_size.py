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
from pressure_flow_gate import signal as prepare, CACHED, LIMIT
from pressure_scale_engine import run_year, FailedFill
from pressure_liquid_path import ORIGINAL, make_inputs

DIR = HOME / "scaled-31"
PLAN = HOME / "scaled-31.json"
KEY = "f7182e315cb6958fbc7e04a07b7a3b70394134893a66f1691da06b0e48b1ad8f"
SPEC = read(PLAN)["design"]
RATES = SPEC["成本"]
LAST = HOME / "impact-30"
PROFILES = [(0, 10000), (1, 10000)]
CHOICES = [(v, f, p) for f in SPEC["参与率"] for v in SPEC["策略"] for p in SPEC["仓位比例"]]
HEADER = "编号 策略 参与率 比例 费用 复投 仓位上限 起点 延迟 连续 递补"
GOLD = {}


def verify():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    ref = read(LAST / "evidence.json")
    assert all(digest(LAST / n) == v for n, v in ref["tables"].items())
    prior = tab(LAST / "paths.csv")
    cases = prior[
        (prior.参与率.isin(SPEC["参与率"]))
        & (prior.退出 == 19)
        & (prior.仓位上限 == 10000)
        & (prior.连续 == 1)
    ]
    with np.load(LAST / "daily.npz", allow_pickle=False) as z:
        all_values = z["days"]
        for i, r in cases.iterrows():
            GOLD[int(r.策略), r.参与率, r.费用, int(r.复投), int(r.起点), int(r.延迟), int(r.递补)] = (
                all_values[i].copy()
            )
    assert len(GOLD) == 9 * 3 * 3 * 2 * 12 * 2
    make_inputs(6)


def signal(key):
    prepare(key)
    src, values, volume = CACHED[key]
    CACHED[key] = src, values[SPEC["策略"]].copy(), volume


def measure(idx, fee, p, lag, wealth, limit, capital, key):
    number, share, method = CHOICES[idx]
    commission, slip = RATES[fee]
    settings = [capital, limit, wealth, commission, slip, 4.0, share, LIMIT[number], method]
    src, w, _ = CACHED[key]
    capacity = ORIGINAL[key[0], key[1], lag, share][7]
    return run_year(
        src,
        w[SPEC["策略"].index(number)],
        np.arange(len(src.clock)) % 6 == p,
        lag,
        settings,
        False,
        1,
        2,
        capacity,
    )[:2]


def run(task):
    idx, fee, p = task
    tag, share, arm = CHOICES[idx]
    totals = []
    failures = []
    reviews = []
    references = []
    cashflows = []
    for lag in (180, 600):
        for wealth, limit in PROFILES:
            header = [idx, tag, share, arm, fee, wealth, limit, p, lag]
            reference = {}
            for continuity in (1,):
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
                    if arm == 1.0:
                        original = GOLD[tag, share, fee, wealth, p, lag, o]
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
            maximum=len(CHOICES) * 3 * 2 * 12 * 2,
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
