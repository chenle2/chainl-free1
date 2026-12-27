from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from dataclasses import replace
from pathlib import Path
import sys
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from entry_filter import candidate, FlowHistory, select_month
from holding_filter import InterestHistory, expansion_rule, reconsider
from position_overlay import PositionInputs
from pressure_inputs import load_data
from pressure_audit import HOME, CASES, tab
from pressure_spreads import tables
from pressure_impact import ORIGINAL, verify
from pressure_liquid_engine import run_year

ROOT = HOME / "interaction-40"
DEST = HOME / "holding-validation"
ARMS = (2, 4, 5, 10, 11, 34, 35)
TRIALS = {}
SERIES = {}


def independent(data):
    spot = tables(data)[2]
    params = candidate()
    output = []
    counts = []
    for i, (left, right) in enumerate(data.spans):
        n = right - left
        ticks = data.clock[left:right]
        axis = np.arange(ticks[0] - 960 * 3600, ticks[-1] - 3600, 3600)
        raw = data.series[i]
        values = raw[958 : 958 + n]
        futures = raw[790 : 958 + n]
        cash = spot[i, : 168 + n]
        signals = PositionInputs(
            ticks,
            data.targets[left:right, 0],
            axis,
            raw[: 958 + n, :, 3],
            raw[: 958 + n, :, 8] > 0,
            values[:, :, 12],
            values[:, :, 11],
            values[:, :, 13],
        )
        flows = FlowHistory(
            axis[-n - 168 :], futures[:, :, 4], futures[:, :, 5], cash[:, :, 4], cash[:, :, 5]
        )
        entries = select_month(signals, flows, params)
        history = InterestHistory(axis[-n - 24 :], raw[934 : 958 + n, :, 9])
        rules = expansion_rule()
        weights = [entries.targets]
        for ix, choice in zip(
            [4, 10, 34],
            (rules, replace(rules, selection="persistent"), replace(rules, increase=0.025)),
            strict=True,
        ):
            plan = reconsider(ticks, entries, history, choice)
            for s in (1, -1):
                np.testing.assert_allclose(
                    np.maximum(s * plan.targets, 0.0).sum(1),
                    np.maximum(s * plan.matching_exposure, 0.0).sum(1),
                    atol=1.0e-12,
                    rtol=0.0,
                )
            weights.extend([plan.targets, plan.matching_exposure])
            active = plan.triggered
            hit = int(active.sum())
            counts.append(
                [
                    int(ticks[0]),
                    ix,
                    n,
                    hit,
                    int((active & (entries.targets > 0)).sum()),
                    int((active & (entries.targets < 0)).sum()),
                    int(plan.excluded.sum()),
                    float(np.abs(plan.targets[active] - entries.targets[active]).sum()),
                ]
            )
        output.append(np.stack(weights))
    return np.concatenate(output, axis=1), counts


def check(key):
    y, o, p, lag, rate, wealth, carry, method, fees = key
    initial, end, trades, cost, holding, day, drawdown = TRIALS[key]
    data, weights = SERIES[y, o]
    w = weights[ARMS.index(method)]
    curve = ORIGINAL[y, o, lag, rate][7]
    cfg = (7.5, 2.0) if fees == "压力" else (10.0, 3.0)
    budget = [initial, 10000.0, wealth, *cfg, 4.0, rate, 0.02]
    stats, net, _, log = run_year(
        data, w, np.arange(len(data.clock)) % 6 == p, lag, budget, True, 1, 2, curve
    )
    err = abs(net.sum() + initial - end)
    flat = abs(net - log[:, :, 5].sum(1)).max()
    np.testing.assert_allclose(
        [end, trades, cost, holding, day, drawdown],
        [initial + net.sum(), stats[10], stats[7], stats[9], stats[5], stats[3]],
        atol=1.0e-5,
        rtol=0.0,
    )
    assert flat < 1.0e-6
    return [*key, len(net), trades, err, abs(stats[7] - cost), flat]


def main(n):
    start = time.time()
    verify()
    truth = read(ROOT / "evidence.json")
    assert digest(ROOT / "annual.csv") == truth["tables"]["annual.csv"]
    assert truth["code"] == digest(Path(__file__).with_name("pressure_compare_pressure.py"))
    months = []
    for key in CASES:
        data = load_data(*key, True)
        w, stats = independent(data)
        SERIES[key] = data, w
        months.extend([*key, *row] for row in stats)
    rows = tab(ROOT / "annual.csv")
    for r in rows[rows.策略.isin(ARMS)].itertuples():
        key = r.年, r.递补, r.起点, r.延迟, r.参与率, r.复投, r.连续, r.策略, r.费用
        assert key not in TRIALS
        TRIALS[key] = r.起始权益, r.结束权益, r.成交数, r.成交支出, r.平均持仓, r.最差日, r.最大回撤
    assert len(TRIALS) == 5 * 6 * 2 * 3 * 2 * 2 * len(ARMS) * 2
    results = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(check, k) for k in TRIALS]):
            results.append(f.result())
            if len(results) % 720 == 0:
                print(len(results), time.time() - start, flush=True)
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    for file, columns, values in [
        ("months", "年 递补 月初 方案 时长 触发 多头 空头 禁止次数 调减总量", months),
        ("actual", "年 递补 起点 延迟 参与率 复投 连续 方案 费用 小时 成交数 权益差 支出差 逐时差", results),
    ]:
        name = DEST / (file + ".csv")
        write_csv(name, columns.split(), sorted(values))
        files[name.name] = digest(name)
    proof = dict(
        program=digest(Path(__file__)),
        reference=digest(ROOT / "evidence.json"),
        code={
            path: digest(Path(__file__).with_name(path))
            for path in ("holding_filter.py", "entry_filter.py", "position_overlay.py")
        },
        tables=files,
        seconds=time.time() - start,
    )
    frozen(DEST / "proof.json", proof)
    print(
        "复现年度",
        len(results),
        "小时",
        sum(q[9] for q in results),
        max(row[11] for row in results),
        max(row[13] for row in results),
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
