from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import ORIGINAL, YEARS, execute, portion
from pilot_minimum_orders import matched
from pilot_monthly_feedback import FORECAST, publish
from pilot_start_robustness import OUTPUT as PRIOR
from pilot_time_coverage import prepare_all, report, risk_files, simulation
from pilot_venue_risk import ENVIRONMENT
from pressure_audit import HOME, tab

from sim.carry_window import screen
from sim.feedback import require
from sim.group_ledger import read
from sim.regime_observation import digest

OUTPUT = HOME / "carry-window-148"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a93c0b8a0e834db73d57c7c77fcac2f75937528d77c3f64399f32dbd2b55e5f3"
SPEC = read(PLAN)["design"]
EXPECTED = {}


def replay(job, cfg, ref, features, mode):
    current = {(2022, 0): ref[2022, 0]}
    for key in YEARS[1:]:
        year = key[0]
        state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
        args = list(portion(key, 0, 12))
        held, selected = features[key]
        old = args[6]
        args[6], scale = screen(
            old,
            selected,
            FORECAST[key, SPEC["训练期"], "原"],
            args[0],
            *ENVIRONMENT[key],
            job[0],
            mode,
            SPEC["时长"],
            SPEC["覆盖"],
            SPEC["现货最少"],
        )
        affected = ((scale != 1) & (held.direction == 0)) | ((old != args[6]) & (held.direction != 0))
        changes = int((affected & (selected != 0)).sum())
        value = execute(key, job, state, args, cfg, scale, changes)
        prior = ref[key].orders
        value.stats = np.r_[
            value.stats,
            ((value.orders != 0) & (prior == 0)).sum(),
            ((value.orders == 0) & (prior != 0)).sum(),
            (abs(value.orders - prior) > 1e-7).sum(),
        ]
        current[key] = value
    return current


def batch(job):
    cfg, ref, features = simulation(job)
    rows, assets, daily, pairs, episodes, orders = [], [], [], [], [], []
    direct = None
    for mode in range(len(SPEC["规则"])):
        current = replay(job, cfg, ref, features, mode) if mode else ref
        if mode == 1:
            direct = current
        if mode == SPEC["主规则"] and job[0] in (1, 2):
            pairs.extend(r for r in matched(148, job, direct, current) if r[5] != 2022)
        records = report(job, cfg, ref, current, mode, SPEC["时长"], SPEC["日损"])
        if mode in (0, 1):
            for alt, row in enumerate(records[0]):
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13], row[14], row[15]],
                    EXPECTED[(*job, mode, alt)],
                    rtol=0,
                    atol=1e-6,
                )
        for items, part in zip((rows, assets, daily, episodes, orders), records, strict=True):
            items.extend(part)
    return rows, assets, np.stack(daily), pairs, episodes, orders


def checks():
    for r in tab(PRIOR / "accounts.csv").itertuples():
        if r.月数 == 48:
            key = r.规模, r.入场, r.高费, r.退出
            account = (*key, 2023, r.名单)
            control = (r.原净收益, r.原回撤, r.原日损, r.原开仓, r.原手续费, r.原资金费, r.原止损)
            if account in ORIGINAL:
                np.testing.assert_allclose(ORIGINAL[account], control, rtol=0, atol=1e-6)
            ORIGINAL[account] = control
            EXPECTED[(*key, 0, r.名单)] = r.原净收益, r.原回撤, r.原日损, r.原开仓, r.原手续费, r.原资金费
            EXPECTED[(*key, 1, r.名单)] = r.新净收益, r.新回撤, r.新日损, r.新开仓, r.新手续费, r.新资金费
    require(len(EXPECTED) == 160, "月度对照不完整")


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "冻结输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/carry_window.py"))}
    output = OUTPUT / "proof.json"
    if output.exists():
        proof = read(output)
        require(all(proof[k] == v for k, v in meta.items()), "程序版本变化")
        require(
            all(digest(OUTPUT / f) == h for f, h in (proof["files"] | proof["risk"]).items()), "归档文件变化"
        )
        print("已核对", OUTPUT)
        return
    prepare_all()
    checks()
    jobs = [(float(s), t, *env) for s in SPEC["规模"] for t in SPEC["时点"] for env in SPEC["费用"]]
    print("原账户核验", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    risk = risk_files(OUTPUT, data, "时长")
    publish(OUTPUT, data, {**meta, "elapsed": time.monotonic() - start, "risk": risk}, "时长")
    print("跨时段持仓复核", len(jobs), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
