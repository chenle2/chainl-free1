from __future__ import annotations
from pathlib import Path
import gc
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from shared_ledger import (
    CASES,
    REG,
    KEEP,
    base,
    SPLIT,
    config,
    run_path,
    result,
    prices,
    history,
    prior,
    Shortfall,
    month_table,
    STATS,
)
from volatility_timing import check, KEY, OUT, SIZES, NAMES, TITLES, LABELS, schedule_for

PREFIX = "年 递补 费用 策略 起点"
INDICATORS = ["总小时", "净收益", "每小时", "最大回撤", "最差日", "最差小时"]


def evaluate(job):
    year, omit, tier, code, quick = job
    versions = prior(year, omit, tier)
    source = history(year, omit, tier, (REG, KEEP)) if year != 2022 else None
    quotes = prices if year == 2022 else source.quotes
    model = dict(config(code, tier), capital=SIZES[code])
    assert not model["reinvest"] and model["lag_hours"] == 1
    control = 7 if code == REG else 6
    outcomes = []
    errors = []
    controls = []
    amounts = []
    path_data = []
    periods = []
    for origin in range(6):
        tag = [year, omit, tier, code, origin]
        schedule, indicators = schedule_for(base(source, code, origin), code, origin)
        amounts.extend([*tag, *r] for r in indicators)
        for lag in SPLIT[tier]:
            for key, events in enumerate(schedule):
                ref = [*tag, lag, key, TITLES[key]]
                try:
                    ledger, exposure, broker = run_path(events, origin, lag, model, quotes)
                    metrics, net = result(ledger)
                except Shortfall as exc:
                    errors.append([*ref, str(exc)])
                    if key == 0:
                        raise
                    continue
                if key == 0:
                    expected, fee, count = versions[control, origin, lag]
                    np.testing.assert_allclose(net, expected, atol=1.0e-6, rtol=0.0)
                    assert abs(metrics[7] - fee) < 1.0e-6 and count == metrics[9]
                    controls.append([*tag, lag, abs(net - expected).max(), metrics[7] - fee])
                    unchanged = net
                matrix = ledger["table"]
                assert matrix.shape == (len(net), 14)
                assert len(metrics) == len(STATS.split())
                data = np.asarray(indicators)
                offsets = ((data[:, 0] - events[0][0]) / 3600).astype(int)
                keys = np.searchsorted(offsets, np.arange(len(net)), side="right") - 1
                category = np.zeros(len(net), dtype=int)
                risk = data[keys, 8]
                valid = keys >= 0
                for month_start, _, _, _, _ in events:
                    off = (month_start - events[0][0]) // 3600
                    next_action = np.searchsorted(offsets, off)
                    skip = offsets[next_action] if next_action < len(offsets) else len(net)
                    valid[off:skip] = False
                category[valid] = np.select(
                    [
                        data[keys[valid], 3].astype(bool),
                        risk[valid] <= 5.0,
                        risk[valid] <= 10.0,
                        risk[valid] <= 20.0,
                    ],
                    [1, 2, 3, 4],
                    default=5,
                )
                total = 0.0
                for bucket in range(6):
                    valid = category == bucket
                    factors = matrix[valid, :7].sum(0)
                    gross = matrix[valid, 9].sum()
                    periods.append(
                        [
                            *ref,
                            bucket,
                            int(valid.sum()),
                            *factors,
                            float(gross),
                            float(unchanged[valid].sum()),
                        ]
                    )
                    total += factors[6]
                assert abs(total - net.sum()) < 1.0e-6
                gross = matrix[:, 9]
                assert abs(gross.mean() - metrics[6]) < 1.0e-7
                outcomes.append(
                    [
                        *ref,
                        *metrics,
                        float(np.mean(abs(matrix[:, 8]))),
                        net.std(ddof=1),
                        float(np.mean(net < 0)),
                        int(np.sum(abs(net) > 10.0)),
                    ]
                )
                path_data.append(net)
            if quick:
                return year, code, tier, len(outcomes), len(indicators), len(errors)
        print(year, omit, code, tier, origin, len(outcomes), len(errors), flush=True)

    result_dir = OUT / f"{tier}-{year}-{omit}-{code}"
    result_dir.mkdir(exist_ok=True, parents=True)
    trial = PREFIX + " 延迟 版本 说明"
    tables = {}
    for name, cols, values in [
        ("accounts", trial + " " + STATS + " 平均净敞口绝对值 小时标准差 负收益占比 超十单位时数", outcomes),
        ("controls", PREFIX + " 延迟 最大误差 成本差", controls),
        ("missing", trial + " 失败原因", errors),
        ("scaling", PREFIX + " " + LABELS, amounts),
        (
            "risk",
            trial + " 预测档位 小时 方向 选币 分配 成本 资金费 平仓准备 净收益 总持仓合计 基准净收益",
            periods,
        ),
    ]:
        fields = cols.split()
        out = result_dir / (name + ".csv")
        assert all(len(r) == len(fields) for r in values)
        write_csv(out, fields, values)
        tables[out.name] = digest(out)
    datafile = result_dir / "series.npz"
    if datafile.exists():
        with np.load(datafile, allow_pickle=False) as cache:
            np.testing.assert_allclose(cache["pnl"], np.stack(path_data), rtol=0, atol=1.0e-7)
    else:
        np.savez_compressed(datafile, pnl=np.stack(path_data))
    tables[datafile.name] = digest(datafile)
    assert len(outcomes) + len(errors) == len(TITLES) * 6 * len(SPLIT[tier])
    frozen(
        result_dir / "verified.json",
        dict(
            rule=KEY,
            script=digest(Path(__file__)),
            plan=digest(Path(__file__).with_name("volatility_timing.py")),
            files=tables,
            valid=len(outcomes),
            failed=len(errors),
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, code, len(outcomes), len(errors)


def main(n, run):
    check()
    assert 1 <= n <= 6 and run in ("check", "full")
    if run == "check":
        for job in ((2022, 0, "pressure", KEEP, True), (2023, 0, "regular", REG, True)):
            print(evaluate(job), flush=True)
        return
    studies = [(y, o, tier, code, False) for y, o in [*CASES, (2022, 0)] for code in NAMES for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as workers:
        tasks = list(workers.map(evaluate, studies))
    print(sum(r[-2] for r in tasks), sum(r[-1] for r in tasks))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
