from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from assemble import ARCHIVE
from compare_models import PathResult, ROOT, tasks
from direct_positions import holdings
from live_confirmation import PRIMARY, PREFIX
from sim.basket import utc, timestamp
from sim.directional import hold
from sim.exposure_guard import limit_reversal
from sim.market_recovery import reduce_shorts
from sim.position_signals import load
from sim.rate_audit import write_csv
from sim.validate_accounts import load_models, periods
from study import POOL, CACHE, MARKS


MODEL = PREFIX + PRIMARY
PARAMETERS = [("original", 0, "none"), ("cash", 0, "always")]
PARAMETERS += [
    (f"{gate}-{interval}", interval, gate)
    for interval in (6, 12, 24)
    for gate in ("always", "weak", "normal")
]


def inputs(mo):
    panel = mo.view.panel
    data = load(ARCHIVE, panel)
    delta = data.entries[:, :, 3] - data.entries[:, :, 4]
    return holdings(delta, mo.view.live, 1)


def gate_assets(mo, period, phase, lag, gap):
    panel = mo.view.panel
    first = mo.initial + phase
    rule = mo.models[MODEL]
    cycle = rule["market_cycle"]
    btc = panel.close[:, panel.symbols.index(cycle["symbol"])]
    prior = mo.previous[MODEL]
    weak = hold(btc < prior * (1 - cycle["loss"]), first, lag, cycle["check"])
    target, step = mo.plan(MODEL, phase, lag)
    assert step == 6
    positions = {interval: hold(gap, first, lag, interval) for interval in (6, 12, 24)}
    flat = np.zeros_like(target)
    short = target.sum(1) < -0.05
    masks = {"always": np.ones_like(weak), "weak": weak, "normal": ~weak}
    valid = np.abs(target).sum(axis=1) > 1.0e-8
    for tag, stride, condition in period:
        if tag == "original":
            yield tag, target
            continue
        neutral = positions[stride] if stride else flat
        active = masks[condition] & valid
        if stride:
            active &= abs(neutral).sum(axis=1) > 0.5
        merged = target * 0.75 + neutral * 0.25
        guarded = limit_reversal(panel, merged, first, lag, rule["short_guard"])
        if "selloff" in rule:
            after = reduce_shorts(panel, guarded, rule["selloff"], first, lag)
            guarded = np.where(short[:, None], after, guarded)
        selected = np.where(active[:, None], guarded, target)
        assert np.max(abs(selected).sum(1)) <= 1.000001 and np.max(abs(selected)) <= 0.250001
        yield tag, selected


def worker(spec):
    k, phases = spec
    tracking = defaultdict(PathResult)
    _, models = load_models(ROOT / "models", [MODEL])
    for mo in periods(POOL, CACHE, models, timestamp("2023-01-01"), timestamp("2026-12-25"), MARKS):
        content = inputs(mo)
        limited = replace(mo, models={MODEL: dict(mo.models[MODEL], reinvest=False)})
        y = utc(mo.start)[:4]
        intervals = [y]
        if utc(mo.start)[:7] >= "2026-10":
            intervals.append("latest")
        for tag, phase, lag, cost in tasks(phases, k):
            for option, values in gate_assets(mo, PARAMETERS, phase, lag, content):
                for segment in intervals:
                    for cap, plan in (("固定", limited), ("复投", mo)):
                        key = option, segment, cap, tag
                        tracking[key].step(plan, MODEL, phase, lag, cost, values, np.zeros(4))
        if k == 0:
            print(utc(mo.start)[:7], len(tracking), flush=True)
    return [[*key, *state.metrics()[:11]] for key, state in tracking.items()]


def main(workers):
    jobs = [(i, range(i, 144, workers)) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        data = sum(pool.map(worker, jobs), [])
    assert len(data) == 146 * 5 * 2 * len(PARAMETERS)
    write_csv(
        ROOT / "position-blend.csv",
        [
            "替换规则",
            "年度",
            "仓位",
            "启动小时或情景",
            "总小时",
            "每小时收益",
            "回撤 %",
            "最佳日归零每小时",
            "最佳三日归零每小时",
            "换仓额",
            "费用",
            "资金费支出",
            "平均名义持仓",
            "成交次数",
            "净值耗尽时刻",
        ],
        data,
    )
    print("paths", len(data), "failed", sum(bool(v[-1]) for v in data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=16)
    main(cli.parse_args().workers)
