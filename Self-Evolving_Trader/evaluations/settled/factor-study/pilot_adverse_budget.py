from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import PICKS, fit, menus
from pilot_breadth_exit import DATA, YEARS, execute, portion
from pilot_carry_window import checks
from pilot_minimum_orders import matched
from pilot_monthly_feedback import publish
from pilot_switch_stability import OUTPUT as PREVIOUS
from pilot_time_coverage import prepare_all, report, risk_files, simulation
from pressure_audit import HOME, tab

from sim.adverse_budget import reserve, trailing_risk
from sim.feedback import require
from sim.group_ledger import read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "adverse-budget-152"
PLAN = OUTPUT.with_suffix(".json")
KEY = "faf75d93167091b412e7d61d66ad5adf72bf8333e16f2004482c6ce4d9545c8b"
SPEC = read(PLAN)["design"]
CONTROL = {}
SHOCK = {}


def prepare():
    prepare_all()
    checks()
    fit()
    for row in tab(PREVIOUS / "profiles.csv").itertuples():
        if row.规则 in (0, 3, 8):
            policy = {0: 0, 3: 1, 8: 2}[row.规则]
            CONTROL[row.规模, row.入场, row.高费, row.退出, policy, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
                row.手续费,
                row.资金费,
            )
    require(len(CONTROL) == 240, "历史参考数目不一致")
    for k in YEARS[1:]:
        args = portion(k, 0, 12)
        prices, scores = trailing_risk(args[5], args[1], SPEC["周期分钟"], SPEC["分位数"])
        for a, b in args[1]:
            h = a + (b - a) // 2
            mid, data = trailing_risk(args[5][a : h + 1], [(0, h - a + 1)], SPEC["周期分钟"], SPEC["分位数"])
            np.testing.assert_allclose(mid, prices[a : h + 1], atol=1e-10, rtol=0, equal_nan=True)
            np.testing.assert_allclose(data, scores[:, a : h + 1], atol=1e-10, rtol=0, equal_nan=True)
        SHOCK[k] = prices, scores


def models(job, features):
    series = {}
    for k in YEARS[1:]:
        options = menus(k, job[0], features[k])
        for mode in (5, 6):
            choices = PICKS[job[0], k[1], mode, SPEC["窗口"]]
            blocks = []
            for i, (a, b) in enumerate(DATA[k].spans):
                selected = choices[(k[0] - 2023) * 12 + i]
                blocks.append(tuple(v[a:b] for v in options[selected]))
            series[k, mode] = tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True))
    return series


def replay(job, cfg, ref, features, series, mode):
    current = {(2022, 0): ref[2022, 0]}
    observed = {}
    for k in YEARS[1:]:
        year = k[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
        args = list(portion(k, 0, 12))
        prior = args[6]
        args[6], scale = series[k, 5 if mode in (1, 8) else 6]
        held, selected = features[k]
        if mode >= 3:
            scale, shock, ready = reserve(
                args[6], scale, selected, *SHOCK[k], args[3][:, :, 4], job[0], mode, cfg
            )
            observed[k] = scale, shock, ready
        changed = (((scale != 1) & (held.direction == 0)) | ((prior != args[6]) & (held.direction != 0))) & (
            selected != 0
        )
        acct = execute(k, job, state, args, cfg, scale, int(changed.sum()))
        old = ref[k].orders
        acct.stats = np.r_[
            acct.stats,
            ((acct.orders != 0) & (old == 0)).sum(),
            ((acct.orders == 0) & (old != 0)).sum(),
            (abs(acct.orders - old) > 1e-7).sum(),
        ]
        current[k] = acct
    return current, observed


def budget_records(job, previous, current, limits):
    rows = []
    for key in YEARS[1:]:
        market = DATA[key]
        scale, shock, ready = limits[key]
        old = previous[key].orders
        new = current[key].orders
        idx = np.nonzero((old != 0) | (new != 0))
        for h, j in zip(*idx, strict=True):
            rows.append(
                [
                    *job,
                    *key,
                    int(market.clock[h]),
                    market.symbols[h, j],
                    old[h, j],
                    new[h, j],
                    scale[h, j],
                    shock[h, j] if ready[h, j] else None,
                    int(ready[h, j]),
                ]
            )
    return rows


def batch(job):
    cfg, ref, features = simulation(job)
    series = models(job, features)
    rows, assets, daily, pairs, episodes, orders, adjustments = [], [], [], [], [], [], []
    previous = None
    for mode in range(len(SPEC["规则"])):
        current, observed = replay(job, cfg, ref, features, series, mode) if mode else (ref, {})
        if mode == 2:
            previous = current
        if mode == SPEC["主规则"] and job[0] == SPEC["主规模"]:
            pairs.extend(r for r in matched(152, job, previous, current) if r[5] != 2022)
            adjustments.extend(budget_records(job, previous, current, observed))
        records = report(job, cfg, ref, current, mode, SPEC["窗口"], SPEC["日损"])
        if mode <= 2:
            for alt, row in enumerate(records[0]):
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13], row[14], row[15]],
                    CONTROL[(*job, mode, alt)],
                    atol=1e-6,
                    rtol=0,
                )
        for dst, part in zip((rows, assets, daily, episodes, orders), records, strict=True):
            dst.extend(part)
    return rows, assets, np.stack(daily), pairs, episodes, orders, adjustments


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "riskModel": digest(Path("sim/adverse_budget.py"))}
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "代码版本变化")
        require(all(digest(OUTPUT / f) == h for f, h in (proof["files"] | proof["risk"]).items()), "收据变化")
        print("已验证", OUTPUT)
        return
    prepare()
    jobs = [(float(s), tick, *env) for s in SPEC["规模"] for tick in SPEC["时点"] for env in SPEC["费用"]]
    print("风险窗口复核", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    risk = risk_files(OUTPUT, data, "窗口")
    fields = [
        "规模",
        "入场",
        "高费",
        "退出",
        "年",
        "名单",
        "整点",
        "币种",
        "原金额",
        "新金额",
        "比例",
        "不利幅度",
        "可用",
    ]
    f = OUTPUT / "sizing.csv"
    write_csv(f, fields, [row for v in data for row in v[6]])
    risk[f.name] = digest(f)
    publish(OUTPUT, data, {**meta, "risk": risk, "elapsed": time.monotonic() - t}, "窗口")
    print("下单金额复核", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
