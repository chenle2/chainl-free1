from __future__ import annotations

import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
import numpy as np

from sim.rate_audit import write_csv
from sim.strategy_replay import PRICE
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges
from sim.regime_replay import risk_metrics
from iteration_study import STUDY, matched
from iteration_walk import checked, path_for
from schedule_profiles import execute
from calendar_forecast import FACTOR
from refit_compare import ROLL

HOME = STUDY / "classification"


def read_windows():
    events = defaultdict(dict)
    with (HOME / "calendar-select.csv").open(encoding="utf-8-sig") as file:
        for item in list(csv.reader(file))[1:]:
            key, period, variable, small, large = item
            events[(period, key)][variable] = (list(map(int, small.split())), list(map(int, large.split())))
    return events


WINDOWS = read_windows()


def filters(uid, month, clock):
    source = WINDOWS[month, uid]
    if set(source) != set(FACTOR):
        raise ValueError("时间分组尚未按月完成")
    for index, kind in enumerate(FACTOR):
        light, heavy = source[kind]

        def calendar(hours):
            if index == 2:
                return (hours // 24 + 3) % 7
            if index == 1:
                return hours % 8
            return hours % 24

        slots = clock // 3600
        yield kind, "避开弱时段", np.isin(calendar(slots), light)
        yield kind, "回避强时段", np.isin(calendar(slots), heavy)
        if index in (0, 1):
            yield kind, "提前一小时", np.isin(calendar(slots + 1), light)


def refit(trial, a):
    if trial.profile.group != PRICE or "members" not in trial.profile.model["spec"]:
        return trial
    from sim.group_ledger import read

    prior = read(STUDY / "refit-legacy" / (utc(a)[:7] + ".json"))["model"]
    assert timestamp(prior["fit_end"]) <= a - 86400
    profile = trial.profile
    control = profile.model
    model = dict(
        control, fit_end=prior["fit_end"], spec=dict(control["spec"], members=prior["spec"]["members"])
    )
    return replace(trial, profile=replace(profile, model=model))


def strategy(trial, proposal, delay, slots, mask, cost, scale, baseline):
    profile = trial.profile
    if profile.group == PRICE:
        multiplier = np.where(mask[:, None], scale, 1.0)
        altered = replace(
            proposal,
            proposals=proposal.proposals[:1] * multiplier,
            secondary=proposal.secondary[:1] * multiplier,
        )
        path = trial.run(altered, 0, cost)
        return risk_metrics(path, profile.capital), path.hourly
    dates = np.arange(len(slots)) % proposal.stride == 0
    plans = np.repeat(proposal.proposals[0], proposal.stride, axis=0)[: len(mask)]
    changes = np.r_[False, mask[1:] != mask[:-1]]
    adjusted = proposal.prepared.copy()
    adjusted[slots] = np.where(mask[:, None], plans * scale, plans)
    return execute(
        trial.market,
        adjusted,
        proposal.first,
        delay,
        dates | changes,
        np.inf if profile.model.get("reinvest") else profile.capital,
        cost,
        baseline,
        proposal.stride,
    )


def simulate(task):
    a, b, price = task
    month = utc(a)[:7]
    output = []
    for loaded in matched(a, b, price):
        trial = refit(loaded, a)
        uid = trial.profile.key
        if price:
            from sim.regime_replay import load_sample

            test = load_sample(ROLL / "blocks" / month / (uid + ".npz"))
        else:
            test = checked(path_for(a) / (uid + ".npz"))
        for lag in (1, 2):
            proposal = trial.propose(lag)
            hours = proposal.hours[trial.profile.phase :]
            slots = np.arange(proposal.first, len(trial.context.clock)) - 1 - lag
            strategies = [("对照", "原计划", 1.0, np.zeros(len(slots), dtype=bool))]
            for rule, mode, pause in filters(uid, month, hours):
                for pressure in (0.0, 0.5):
                    strategies.append((rule, mode, pressure, pause))
            for idx, title, cost in (
                [(0, "常规", trial.profile.cost), (1, "成本上调", trial.higher)]
                if lag == 1
                else [(2, "信息滞后", trial.profile.cost)]
            ):
                for rule, mode, scale, pause in strategies:
                    compare = rule == "对照"
                    array, pnl = strategy(trial, proposal, lag, slots, pause, cost, scale, compare)
                    if compare:
                        np.testing.assert_allclose(pnl, test.reference[idx], rtol=0.0, atol=1.0e-6)
                    output.append(
                        [uid, month, title, rule, mode, scale, len(pnl), int(pause.sum()), *array.tolist()]
                    )
    print(month, price, len(output), flush=True)
    return output


if __name__ == "__main__":
    dates = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    jobs = [(a, b, q) for a, b in dates for q in (False, True) if not q or a >= timestamp("2026-05-01")]
    with ProcessPoolExecutor(max_workers=9, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(simulate, jobs), [])
    write_csv(
        HOME / "calendar-executions.csv",
        [
            "账户",
            "月份",
            "情景",
            "条件",
            "动作",
            "剩余比例",
            "时长",
            "信号小时数",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "成交数",
            "名义持仓",
            "耗尽",
            "不利时净值",
            "亏损合计",
            "盈利合计",
        ],
        rows,
    )
    print(len(rows), sum(row[14] >= 0 for row in rows))
