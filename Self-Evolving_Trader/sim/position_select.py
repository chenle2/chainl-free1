from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .position_signals import INTERVALS
from .rate_fit import month_edges
from .rotation_select import shift


def benchmark(rule):
    return tuple(rule[k] for k in ("base", "mode", "k", "stride"))


def read(folder, first, end):
    rules = json.loads((folder / "rules.json").read_text())
    data = []
    hours = []
    config = None
    for left, right in month_edges(first, end):
        path = folder / f"{utc(left)[:7]}.npz"
        with np.load(path, allow_pickle=False) as raw:
            spec = json.loads(str(raw["config"]))
            if config is not None and spec != config:
                raise ValueError("持仓对照配置不一致")
            config = spec
            if int(raw["start"]) != left or int(raw["end"]) != right or len(raw["results"]) != len(rules):
                raise ValueError("持仓评估区间或策略数量不一致")
            coverage = json.loads(str(raw["coverage"]))
            expected = (right - left) // 3600
            anchor = left - (spec["lag"] + 1 + max(INTERVALS)) * 3600
            last = right - (spec["lag"] + 2) * 3600
            if (
                spec.get("lookback") != max(INTERVALS)
                or coverage.get("first") != utc(anchor)
                or coverage.get("last") != utc(last)
                or coverage.get("hours") != expected
                or coverage.get("source") != str(raw["source"])
                or not np.array_equal(spec["offsets"], raw["offsets"])
            ):
                raise ValueError("持仓观测时间、数据摘要或启动偏移不一致")
            data.append(raw["results"])
            hours.append(expected)
    return rules, np.stack(data), np.asarray(hours), config


def ranking(rules, data, hours):
    peers = {benchmark(r): i for i, r in enumerate(rules) if r["scale"] == 0}
    reference = np.asarray([peers[benchmark(r)] for r in rules])
    earned = data[:, :, :, 0]
    after = earned - 0.5 * data[:, :, :, 2]
    nominal = earned.sum(axis=0) / hours.sum()
    stress = after.sum(axis=0) / hours.sum()
    premium = stress - stress[reference]
    average = nominal.mean(axis=1)
    typical = np.median(stress, axis=1)
    tail = np.quantile(stress, 0.2, axis=1)
    lift = np.median(premium, axis=1)
    ex = (after.sum(axis=0) - np.maximum(after.max(axis=0), 0)).mean(axis=1) / hours.sum()
    used = np.array([r["scale"] != 0 for r in rules])
    consistent = (ex > 0) & (tail > 0) & (lift > 0) & used
    scores = np.where(consistent, 0.35 * average + 0.35 * typical + 0.15 * tail + 0.15 * ex, -np.inf)
    return dict(speed=average, typical=typical, tail=tail, premium=lift, ex=ex, score=scores, control=reference)


def choose(rules, data, hours):
    ranks = ranking(rules, data, hours)

    def select(score, side, count):
        seen = set()
        selected = []
        for i in np.argsort(-score, kind="stable"):
            rule = rules[i]
            if not np.isfinite(score[i]):
                break
            if side and rule["mode"] != side:
                continue
            if rule["feature"] in seen:
                continue
            seen.add(rule["feature"])
            selected.append(int(i))
            if len(selected) == count:
                break
        return selected

    leaders = dict(
        rate=select(ranks["speed"], None, 1),
        matched=select(ranks["score"], None, 1),
        three=select(ranks["score"], None, 3),
        neutral=select(ranks["score"], "both", 1),
        bear=select(ranks["score"], "short", 1),
        upward=select(ranks["score"], "long", 1),
    )
    arms = {}
    for key, indices in leaders.items():
        arms["oi_" + key] = [rules[i] for i in indices]
        arms["without_" + key] = [rules[ranks["control"][i]] for i in indices]
    return arms


def prepare(folder, history, start, end, window):
    last = shift(end - 1, -1)
    rules, matrix, durations, config = read(folder, history, last)
    positions = {shift(history, i): i for i in range(len(durations) + 1)}
    plans = {}
    for left, right in month_edges(start, end):
        cutoff = shift(left, -1)
        stop = positions[cutoff]
        first = max(0, stop - window)
        if stop - first < 3:
            raise ValueError("可用的完整拟合月份过少")
        choices = choose(rules, matrix[first:stop], durations[first:stop])
        plans[utc(left)] = dict(
            start=utc(shift(history, first)), cutoff=utc(cutoff), end=utc(right), groups=choices
        )
    execution = dict(
        size=config["market_count"],
        lag=config["lag"],
        minimum=config["threshold"],
        capital=config["capital"],
        observations=config["observations"],
    )
    return dict(config=execution, selection=plans)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--history", type=timestamp, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--window", type=int, default=12)
    args = cli.parse_args()
    plan = prepare(args.folder, args.history, args.start, args.end, args.window)
    atomic_json(args.output, plan)
    print(len(plan["selection"]), list(plan["selection"])[-1])


if __name__ == "__main__":
    main()
