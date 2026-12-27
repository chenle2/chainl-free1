from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from microstructure.watch import atomic_json
from .basket import load_panel, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .walk_forward import candidate_rank, select


def fit(root, method, until, rule):
    if method not in ("vote", "top", "slow"):
        raise ValueError("未支持的组合")
    start = timestamp("2025-11-15")
    p = load_panel(root, "1h", start, until)
    scenario = scenario_for(p, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    ranked = candidate_rank(p, timestamp("2025-12-01"), until, scenario)
    members = select(ranked, 9)
    if not members:
        raise ValueError("没有满足压力测试要求的模型")
    if method == "top":
        spec = ranked[0]["spec"]
    else:
        spec = dict(kind="ensemble", members=members, threshold=0.3 if method == "slow" else 0.0)
    return dict(
        spec=dict(spec, symbols=list(p.symbols), seconds=3600),
        origin=utc(start),
        fit_end=utc(until),
        scenario=asdict(scenario),
        rolling_method=method,
        continuation=rule,
        choices=len(ranked),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--ranking", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    ranking = json.loads(args.ranking.read_text())
    if not ranking["passed"]:
        cli.error("没有通过风险筛选的候选")
    model = fit(args.state, ranking["method"], timestamp(ranking["end"]), ranking["winner"]["rule"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "model.json"
    if target.exists():
        raise FileExistsError(target)
    atomic_json(target, model)
    print(model["rolling_method"], model["fit_end"], model["continuation"])


if __name__ == "__main__":
    main()
