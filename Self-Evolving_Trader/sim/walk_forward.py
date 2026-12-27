from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .adaptive import assess, grid, indicators, positions
from .basket import load_panel, metrics, rates, replay, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import persist


def months(start, end):
    value = datetime.fromtimestamp(start, timezone.utc)
    result = []
    while value.timestamp() < end:
        result.append(int(value.timestamp()))
        value = value.replace(year=value.year + int(value.month == 12), month=value.month % 12 + 1, day=1)
    return np.array(result + [end])


def grade(panel, scenario):
    offsets = np.flatnonzero((panel.time % 86400) == 0)
    day = panel.time[offsets].astype("datetime64[s]").astype("datetime64[M]").astype(int)
    months = np.r_[0, 1 + np.flatnonzero(np.diff(day))]
    costs = rates(panel, scenario)
    return months, costs


def candidate_rank(panel, begin, end, scenario):
    sub = panel.cut(begin, end)
    periods, expenses = grade(sub, scenario)
    ranking = []
    groups = indicators(panel)
    start = panel.time.searchsorted(begin)
    stop = panel.time.searchsorted(end)
    for spec, signal in grid(panel, groups):
        result = assess(signal[start:stop], sub, scenario, expenses, periods)
        if result["fills"] > 0:
            ranking.append(dict(spec=spec, **result))
    ranking.sort(key=lambda x: -x["score"])
    return ranking


def select(ranking, count):
    selected = {}
    for trial in ranking:
        if trial["stress"] <= 0 or trial["positive_months"] * 2 < len(trial["months"]):
            continue
        member = trial["spec"]
        selected.setdefault(member["indicator"], member)
        if len(selected) == count:
            break
    return list(selected.values())


def signals(panel, groups, members):
    if not members:
        return np.zeros_like(panel.close)
    return np.mean([positions(panel.time, groups[m["indicator"], m["lookback"]], m) for m in members], axis=0)


def run(root, until, start, fit, origin):
    panel = load_panel(root, "1h", origin, until)
    scenario = scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    out = {key: np.zeros_like(panel.close, dtype=np.int8) for key in ("top", "vote", "slow", "neutral")}
    dates = months(start, until)
    log = []
    for boundary, stop in zip(dates, dates[1:]):
        history = panel.cut(origin, stop)
        ranking = candidate_rank(panel.cut(origin, boundary), fit, boundary, scenario)
        groups = indicators(history)
        members = select(ranking, 9)
        raw = signals(history, groups, members)
        sub = slice(*panel.time.searchsorted([boundary, stop]))
        top = signals(history, groups, [ranking[0]["spec"]]) if members else raw
        centered = raw - raw.mean(axis=1, keepdims=True)
        out["top"][sub] = top[sub]
        out["vote"][sub] = persist(raw, 0.0)[sub]
        out["slow"][sub] = persist(raw, 0.3)[sub]
        out["neutral"][sub] = persist(centered, 0.3)[sub]
        log.append(dict(start=utc(boundary), stop=utc(stop), members=members, top=ranking[0]["spec"]))
        print(utc(boundary), len(members), flush=True)
    summary = {}
    for k, signals_all in out.items():
        model = {}
        for tag, settings in [
            ("base", ExecutionCosts(4.0, 1.0, 5.0)),
            ("stress", ExecutionCosts(10.0, 3.0, 5.0)),
        ]:
            sc = scenario_for(panel, 500.0, settings)
            ledger = replay(panel, signals_all, sc, 1, rates(panel, sc))
            vals = metrics(panel, ledger, sc, start, until)
            vals["months"] = [
                float(ledger.change[slice(*panel.time.searchsorted([lo, hi]))].sum() / 100)
                for lo, hi in zip(dates, dates[1:])
            ]
            model[tag] = vals
        summary[k] = model
        print(
            k,
            [
                (key, round(v["net_pct"], 2), v["best_five_hours"], v["daily_positive"], v["days"])
                for key, v in model.items()
            ],
            flush=True,
        )
    return dict(folds=log, summary=summary, origin=utc(origin), fit=utc(fit))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, default="2026-03-01")
    cli.add_argument("--end", type=timestamp, default="2026-12-01")
    cli.add_argument("--fit", type=timestamp, default="2025-12-01")
    cli.add_argument("--origin", type=timestamp, default="2025-11-15")
    args = cli.parse_args()
    if not args.origin + 336 * 3600 <= args.fit < args.start < args.end:
        cli.error("需要完整预热、拟合与验证时段")
    result = run(args.state, args.end, args.start, args.fit, args.origin)
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
