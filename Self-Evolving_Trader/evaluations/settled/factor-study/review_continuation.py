from __future__ import annotations
from collections import defaultdict
import sys
import math
import gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from breadth_memory import (
    base,
    config,
    history,
    prices,
    CASES,
    SPLIT,
    REG,
    KEEP,
    Shortfall,
    path,
    broker_for,
    full,
    month_table,
)
from review_duration import KEY, SPEC, DIR, PRIOR, HORIZONS, HEADER, design, costs, evaluate

BASE = "年 递补 费用 启动 延迟"
METRIC = "小时 每小时净收益 净收益 最大回撤 最差日 最差小时 总成本 资金费 成交数 计划次数 实际减仓次数 减仓额 未成交 部分成交"
PHASES = ("减仓后五小时", "紧接一小时", "其余后续时段", "首次干预前")


def simulate(months, model, delay, quotes, answers, version, initial):
    active = {1: 5, 2: 6, 3: 11, 4: 17, 5: 11}
    equity = 10000.0
    broker = broker_for(delay, model, quotes, months)
    frames = []
    records = []
    fees = count = 0
    for month, plan, origin in zip(months, answers, initial, strict=True):
        a, b, v, weights, schedule = month
        empty = np.zeros(len(v.panel.symbols))
        if version == 0:
            data = origin
        else:
            selected = {
                k: (3 if version == 5 else 1) for k, signals in plan.items() if signals[active[version]]
            }
            data = path(
                v, model, a, b, weights, schedule, broker, equity, 0, len(schedule), empty, empty, selected
            )
        rows, trades, _, held, _, _, orders = data
        line = costs(v, rows, held, empty, 0.0, 0)
        fees += math.fsum(r[4] for r in trades)
        count += len(trades)
        equity = rows[-1][2]
        records.extend(orders)
        frames.append(line)
    frame = np.vstack(frames)
    gains = frame[:, 4]
    nav = 10000 + np.r_[0.0, gains.cumsum()]
    assert (
        abs(nav[-1] - equity) < 1.0e-6
        and abs(frame[:, 1].sum() + fees) < 1.0e-6
        and abs(frame[:, 3].sum()) < 1.0e-6
    )
    if version:
        assert count == len(broker.records)
    dd = 100 * (1 - nav / np.maximum.accumulate(nav)).max()
    good = [v for v in records if v[2] and not v[3] and v[5] > 1.0e-8]
    info = [
        len(gains),
        gains.mean(),
        gains.sum(),
        dd,
        gains.reshape(-1, 24).sum(1).min(),
        gains.min(),
        fees,
        -frame[:, 2].sum(),
        count,
        len(records),
        len(good),
        math.fsum(v[5] for v in good),
        broker.tally["未成交"] if version else None,
        broker.tally["部分"] if version else None,
    ]
    return info, frame, records


def attribute(start, baseline, actual, orders):
    focus = [(int(r[0]) - start) // 3600 for r in orders if r[2] and not r[3] and r[5] > 1.0e-8]
    mark = np.full(len(baseline), -100000, dtype=int)
    if focus:
        mark[focus] = focus
    index = np.maximum.accumulate(mark)
    elapsed = np.arange(len(baseline)) - index
    stage = np.select([index < 0, elapsed < 5, elapsed == 5], [3, 0, 1], default=2)
    delta = actual - baseline
    assert np.max(abs(delta[stage == 3]), initial=0) < 1.0e-6
    parts = []
    for n, description in enumerate(PHASES):
        mask = stage == n
        values = delta[mask].sum(0)
        assert abs(values[4] - values[:4].sum()) < 1.0e-6
        parts.append([n, description, int(mask.sum()), *values])
    assert abs(sum(r[-1] for r in parts) - delta[:, 4].sum()) < 1.0e-6
    return parts


def inputs(year, omit, tier):
    directory = PRIOR / f"{tier}-{year}-{omit}"
    certificate = directory / "receipt.json"
    data = read(certificate)
    assert all(digest(directory / k) == v for k, v in data["files"].items())
    with np.load(directory / "hours.npz", allow_pickle=False) as z:
        values = z["net"]
    events = pd.read_csv(directory / "events.csv")
    recorded = pd.read_csv(directory / "results.csv")
    return events, recorded, values, digest(certificate)


def simulate_year(task):
    year, omit, tier, test = task
    events, scores, expected, certificate = inputs(year, omit, tier)
    source = history(year, omit, tier, (REG, KEEP)) if year != 2022 else None
    quotes = prices if year == 2022 else source.quotes
    model = dict(config(REG, tier), capital=2500)
    records = []
    summary = []
    changes = []
    pieces = []
    proof = []
    failed = []
    paths = []
    for phase in range(6):
        months = base(source, REG, phase)
        for lag in SPLIT[tier]:
            prefix = [year, omit, tier, phase, lag]
            timing = events[(events.启动 == phase) & (events.延迟 == lag)]
            lookup = {(r.启动, r.延迟, r.版本): i for i, r in scores.iterrows()}
            output = []
            saved = defaultdict(list)
            previous = [{} for _ in months]
            _, reference, _, starting = full(months, model, lag, quotes, 0, previous, {})
            checked = 0
            for month, baseline in zip(months, starting, strict=True):
                begin, end, v, signal, active = month
                shortlist = {}
                limits = timing[(timing.时间 >= begin) & (timing.时间 < end)]
                for row in limits.sort_values("时间").itertuples():
                    k = int((row.时间 - begin) // 3600)
                    assert k > 0 and active[k - 1] and not active[k]
                    choices, cases = evaluate(k, month, model, lag, quotes, baseline, row, saved)
                    shortlist[k] = choices
                    records.extend([*prefix, *event] for event in cases)
                    checked += 1
                output.append(shortlist)
            assert checked == len(timing)
            for arm in range(6):
                try:
                    info, matrix, tickets = simulate(months, model, lag, quotes, output, arm, starting)
                except Shortfall as err:
                    failed.append([*prefix, arm, str(err)])
                    if arm <= 1:
                        raise
                    continue
                if arm <= 1:
                    idx = lookup[phase, lag, 0 if arm == 0 else 5]
                    delta = matrix[:, 4] - expected[idx]
                    old = scores.loc[idx]
                    assert (
                        np.max(abs(delta)) < 1.0e-6
                        and abs(info[6] - old.交易总成本) < 1.0e-6
                        and info[8] == old.成交数
                    )
                    if not arm:
                        np.testing.assert_allclose(matrix[:, 4], reference, atol=1.0e-6, rtol=0)
                        control = matrix
                        info[-2:] = [int(old.未成交), int(old.部分成交)]
                    proof.append([*prefix, arm, abs(delta).max(), info[6] - old.交易总成本])
                changes.extend([*prefix, arm, *item] for item in tickets)
                summary.append([*prefix, arm, *info])
                paths.append(matrix[:, 4])
                for block in attribute(months[0][0], control, matrix, tickets):
                    pieces.append([*prefix, arm, *block])
            if test:
                return year, tier, checked, len(summary), len(records), len(changes), len(failed)
        print(year, omit, tier, phase, len(summary), len(records), len(failed), flush=True)

    folder = DIR / f"{tier}-{year}-{omit}"
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for file, cols, rows in (
        ("episodes", BASE + " " + HEADER, records),
        ("accounts", BASE + " 版本 " + METRIC, summary),
        ("changes", BASE + " 版本 时间 行为 方向符合 风控覆盖 请求额 实际额 笔数", changes),
        (
            "phases",
            BASE + " 版本 阶段编号 时段 总小时 价格影响 交易成本影响 资金费影响 估值准备影响 净增量",
            pieces,
        ),
        ("proof", BASE + " 版本 净收益误差 成本差", proof),
        ("rejected", BASE + " 版本 原因", failed),
    ):
        location = folder / (file + ".csv")
        assert all(len(r) == len(cols.split()) for r in rows)
        write_csv(location, cols.split(), rows)
        tables[location.name] = digest(location)
    target = folder / "hours.npz"
    if not target.exists():
        np.savez_compressed(target, net=np.stack(paths))
    else:
        with np.load(target, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(paths), atol=1.0e-8, rtol=0)
    tables[target.name] = digest(target)
    assert len(summary) + len(failed) == 36 * len(SPLIT[tier])
    frozen(
        folder / "index.json",
        dict(
            plan=KEY,
            control=certificate,
            code=digest(Path(__file__)),
            prior=digest(Path(__file__).with_name("review_duration.py")),
            files=tables,
            valid=len(summary),
            failures=len(failed),
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, len(summary), len(records), len(failed)


def run(n, run_type):
    design()
    assert 1 <= n <= 6 and run_type in ("pilot", "all")
    assert len(read(SPEC)["design"]["variants"]) == 6 and HORIZONS == (5, 6, 11, 17)
    if run_type == "pilot":
        for item in [(2023, 0, "regular", True), (2022, 0, "pressure", True)]:
            print(simulate_year(item), flush=True)
        return
    tasks = [(y, o, tier, False) for y, o in [*CASES, (2022, 0)] for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(simulate_year, tasks))
    print(sum(r[3] for r in results), sum(r[4] for r in results), sum(r[5] for r in results))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
