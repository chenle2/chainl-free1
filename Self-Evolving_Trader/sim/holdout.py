from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import readonly, scenario_for, timestamp, utc
from .continuation import candidates
from .minute_audit import audit
from .engine import ExecutionCosts
from .continuation import research


def evaluate(state, model_path, start, end):
    raw = model_path.read_bytes()
    model = json.loads(raw)
    if timestamp(model["fit_end"]) > start:
        raise ValueError("拟合数据越过评估起点")
    sample = candidates(state, model, start, end, "1m")
    panel = sample[0]
    if timestamp(model["fit_end"]) == start:
        for values in sample[1].values():
            values[:2] = 0
    with closing(readonly(state / "bars-1m.sqlite3")) as conn:
        columns = []
        for s in panel.symbols:
            rows = conn.execute(
                """SELECT open FROM bars WHERE source='binance' AND symbol=? AND interval='1m'
              AND time>=? AND time<? AND time%3600=60 ORDER BY time""",
                (s, start, end),
            ).fetchall()
            columns.append(np.array(rows).ravel())
    delayed = np.column_stack(columns)
    if delayed.shape != panel.open.shape:
        raise ValueError("缺少延迟执行价格")
    measured = audit(sample, model["continuation"], delayed)
    scenario = scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    _, hourly = research(sample, scenario, [model["continuation"]], execution_open=delayed)
    return dict(
        model=hashlib.sha256(raw).hexdigest(),
        symbols=panel.symbols,
        first_utc=utc(start),
        end_utc=utc(end),
        scenarios=measured,
        delayed_hourly=hourly,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = evaluate(args.state, args.model, args.start, args.end)
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
