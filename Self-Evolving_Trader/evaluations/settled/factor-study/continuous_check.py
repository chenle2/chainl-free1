from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import numpy as np

from earlier_fits import ROOT, OUTPUT, matched, read, utc, month_edges, timestamp, write_csv
from iteration_study import LOC
from sim.strategy_replay import settle_hourly, HourlyMarket
from sim.regime_report import block_range
from sim.engine import ExecutionCosts
from discretion_trials import danger, flags
from sim.basket import load_panel
from sim.minute_cache import load
from sim.net_rate import from_frame
from sim.legacy_replay import HourlyPlan
import csv

NAME = "original.hour-v7"
FIRST = timestamp("2026-01-01")
END = timestamp("2026-12-25")
WARM = timestamp("2026-05-01")
COSTS = (ExecutionCosts(4.0, 1.0, 5.0), ExecutionCosts(10.0, 3.0, 5.0))


def orders(bounds):
    a, b = bounds
    trial = next(item for item in matched(a, b, True) if item.profile.key == NAME)
    model = trial.profile.model
    fitted = read(ROOT / (utc(a)[:7] + ".json"))["model"]
    assert timestamp(fitted["fit_end"]) <= a - 86400
    cfg = dict(model, spec=dict(model["spec"], members=fitted["spec"]["members"]), fit_end=fitted["fit_end"])
    trial = replace(trial, profile=replace(trial.profile, model=cfg))
    with (OUTPUT / "legacy-update.csv").open(encoding="utf-8-sig") as file:
        policies = {
            r["改动选择"]: r["规则"]
            for r in csv.DictReader(file)
            if r["模拟开始 UTC"] == utc(a) and r["账户"] == NAME
        }
    if a < WARM:
        policies = {"原规则": "原策略"}
    result = {}
    for lag in (1, 2):
        original = trial.propose(lag)
        pos = original.proposals[0]
        second = original.secondary[0]
        signs = danger(trial.context, original.slots, pos)
        other = danger(trial.context, original.slots, second)
        current = {}
        for name, choice in policies.items():
            if choice == "原策略":
                current[name] = pos, second
                continue
            flag, mode = choice.split(" / ")
            nominal = flags(signs[flag] & (abs(pos) > 0.04), original.hours % 21600 == 0, mode)
            optional = flags(other[flag] & (abs(second) > 0.04), original.hours % 21600 == 0, mode)
            current[name] = np.where(nominal, 0.5 * pos, pos), np.where(optional, 0.5 * second, second)
        result[lag] = original.prepared, current
    return result, trial.profile


def main():
    items = month_edges(FIRST, END)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(orders, items))
    source = load_panel(LOC, "1h", FIRST, END)
    market = from_frame(source, read(LOC / "quotes.json")["rules"])
    minute = load(LOC / "execution.npz", source)
    target = HourlyMarket(market, None, minute, 0, len(source.time))
    start = int((WARM - FIRST) // 3600)
    rows = []
    monthly = []
    for lag in (1, 2):
        names = list(records[-1][0][lag][1])
        choices = []
        for variant in names:
            first = []
            second = []
            gates = []
            trigger = []
            for data, profile in records:
                block, actions = data[lag]
                action = actions.get(variant, actions["原规则"])
                first.append(action[0])
                second.append(action[1])
                gates.append(block.limits)
                trigger.append(block.trigger)
            combined = HourlyPlan(
                np.vstack(first),
                np.vstack(second),
                np.concatenate(gates),
                np.concatenate(trigger),
                block.parameters,
            )
            from sim.strategy_replay import Targets

            pos = Targets(
                source.time,
                np.arange(len(source.time)),
                np.arange(len(source.time)),
                combined.primary[None],
                combined,
                combined.alternate[None],
                1,
                lag,
                0,
            )
            choices.append((variant, pos, profile))
        for cost in COSTS:
            for delay in (0, 60, 180):
                original = None
                for variant, pos, profile in choices:
                    result = settle_hourly(target, pos, profile, 0, cost, delay)
                    path = result.hourly[start:]
                    if original is None:
                        original = path
                    assert result.failure == len(source.time)
                    curve = 10000 + np.r_[0.0, path.cumsum()]
                    dd = 1.0 - curve / np.maximum.accumulate(curve)
                    values = []
                    hours = []
                    for a, b in items[4:]:
                        sub = (source.time[start:] >= a) & (source.time[start:] < b)
                        values.append((path[sub] - original[sub]).sum())
                        hours.append(sub.sum())
                        monthly.append(
                            [
                                utc(a)[:7],
                                lag,
                                cost.spread,
                                delay,
                                variant,
                                sub.sum(),
                                original[sub].sum(),
                                path[sub].sum(),
                                values[-1],
                            ]
                        )
                    lo, hi = block_range(np.array(values), np.array(hours), 5000, 89770)
                    rows.append(
                        [
                            lag,
                            cost.spread,
                            delay,
                            variant,
                            len(path),
                            original.mean(),
                            path.mean(),
                            (path - original).mean(),
                            max(dd) * 100,
                            lo,
                            hi,
                            sum(v > 1.0e-7 for v in values),
                            np.sum(np.abs(path - original) > 1.0e-7),
                        ]
                    )
    write_csv(
        OUTPUT / "legacy-continuous.csv",
        [
            "信号小时",
            "价差",
            "成交延时",
            "方法",
            "时长",
            "原每小时",
            "新每小时",
            "增量",
            "最大回撤",
            "配对下界",
            "配对上界",
            "改善月数",
            "变动小时数",
        ],
        rows,
    )
    write_csv(
        OUTPUT / "legacy-months.csv",
        ["月份", "信号小时", "价差", "成交延时", "方法", "时长", "原收益", "新收益", "增量"],
        monthly,
    )
    print(
        len(rows),
        len(monthly),
        [(r[3], round(r[7], 5)) for r in rows if r[0] == 1 and r[1] == 4 and r[2] == 0],
    )


if __name__ == "__main__":
    main()
