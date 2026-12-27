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
from sim.adaptive import normalized
from sim.position_signals import standardized
from sim.predicted import forecasts
from sim.net_rate import weights
from sim.position_signals import load
from sim.rate_audit import write_csv
from sim.validate_accounts import load_models, periods
from study import POOL, CACHE, MARKS


MODEL = PREFIX + PRIMARY
PARAMETERS = [("original", 0.0, 0.0)]
for alpha in (-0.15, 0.15, 0.35):
    PARAMETERS.extend(
        ((f"cycle_{alpha}", alpha, 0.0), (f"ridge_{alpha}", 0.0, alpha), (f"combined_{alpha}", alpha, alpha))
    )
PARAMETERS.extend((("reduce_opposite", 0.0, 0.0), ("reduce_aligned", 0.0, 0.0)))


def inputs(mo):
    panel = mo.view.panel
    data = load(ARCHIVE, panel)
    delta = data.entries[:, :, 3] - data.entries[:, :, 4]
    valid = mo.view.live & np.isfinite(delta)
    use = valid & (valid.sum(axis=1, keepdims=True) >= 16)
    influence = standardized(np.where(use, delta, np.nan))
    basket = holdings(delta, mo.view.live, 1)
    ranking = mo.alternative[MODEL]
    current = normalized(ranking.scores)
    month = utc(mo.start)[:7]
    previous = forecasts(CACHE[int(month[:4])], month, panel, mo.initial)["risk_ridge_48"]
    np.testing.assert_array_equal(weights(previous, 1, "short", 4), mo.inputs.baskets["ridge"])
    altered = []
    for rule, target, regular in PARAMETERS:
        sample = mo
        if target:
            candidate = replace(ranking, scores=current + influence * target)
            sample = replace(sample, alternative={MODEL: candidate})
        if regular:
            choose = weights(previous + influence * regular, 1, "short", 4)
            version = replace(mo.inputs, baskets={**mo.inputs.baskets, "ridge": choose})
            sample = replace(sample, inputs=version)
        altered.append((rule, sample))
    return altered, basket


def gate_assets(mo, phase, lag, gap):
    scenarios, gap_weights = gap
    original = None
    for label, variant in scenarios:
        if label.startswith("reduce_"):
            selected = hold(gap_weights, mo.initial + phase, lag, 6)
            sign = 1 if label == "reduce_aligned" else -1
            plan = np.where(sign * selected * original > 0, original * 0.75, original)
        else:
            plan, cadence = variant.plan(MODEL, phase, lag)
            assert cadence == 6
            if label == "original":
                original = plan
        assert np.max(abs(plan).sum(1)) <= 1.0000001 and abs(plan).max() <= 0.2500001
        yield label, plan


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
            for option, values in gate_assets(mo, phase, lag, content):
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
        ROOT / "position-ranking.csv",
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
