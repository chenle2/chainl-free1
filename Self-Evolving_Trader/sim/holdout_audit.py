from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import positive_streaks, scenario_for, timestamp, utc, load_panel
from .continuation import research, candidates
from .engine import ExecutionCosts
from .verify_windows import verify


def windows(result):
    changes = np.asarray(result["hourly"])
    counts, peaks = positive_streaks(changes, 5)
    outcomes = []
    for index in range(4, len(changes)):
        rows = result["records"][index - 4 : index + 1]
        symbols = set(s for s, k in zip(result["symbols"], counts[index]) if k >= 5)
        failed = set(t["symbol"] for h in rows for t in h["transactions"] if t["missed"])
        start = timestamp(rows[0]["time"])
        end = start + 18000
        failed.update(s for ts, s in result["missing_depth"] if start <= ts <= end)
        valid = sorted(symbols - failed)
        pnl = changes[index - 4 : index + 1].sum(axis=0)
        open_count = sum(t["end_qty"] != 0 for t in rows[-1]["transactions"])
        outcomes.append(
            dict(
                start=utc(start),
                end=utc(end),
                net=float(pnl.sum()),
                peak=int(peaks[index]),
                confirmed=len(valid),
                qualified=valid,
                incomplete=sorted(failed),
                open_at_end=open_count,
                aggregate=[round(float(h.sum()), 5) for h in changes[index - 4 : index + 1]],
            )
        )
    return outcomes


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--sample-start", type=timestamp, required=True)
    cli.add_argument("--sample-hours", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--post-only", action="store_true")
    cli.add_argument("--opening-slot", choices=["early", "middle", "open", "late"], default="open")
    args = cli.parse_args()
    ref = json.loads(args.model.with_name("holdout.json").read_text())
    raw = args.model.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["model"]:
        raise ValueError("模型版本不匹配")
    model = json.loads(raw)
    begin = timestamp(ref["first_utc"])
    stop = timestamp(ref["end_utc"])
    sample = candidates(args.state, model, begin, stop, "1m")
    p = sample[0]
    offset = {"early": 0, "middle": 1, "open": 1, "late": 3}[args.opening_slot]
    delayed = load_panel(args.state, "1m", begin, stop, required_funding=False).open[offset::60].copy()
    result = {}
    for key, cost in [("standard", ExecutionCosts(4, 1, 5)), ("stress", ExecutionCosts(10, 3, 5))]:
        sc = scenario_for(p, 500.0, cost)
        states = {args.sample_start: None}
        rows, series = research(sample, sc, [model["continuation"]], execution_open=delayed, checkpoints=states)
        if key == "standard" and offset == 1:
            np.testing.assert_allclose(np.array(series), ref["delayed_hourly"], atol=1e-8)
        for use_depth in (True,) if args.post_only or args.opening_slot != "open" else (True, False):
            check = verify(
                args.state,
                args.sample_start,
                args.sample_start + 3600 * args.sample_hours,
                states[args.sample_start],
                sample,
                model["continuation"],
                sc,
                use_depth,
                post_only=args.post_only,
                opening_slot=args.opening_slot,
            )
            label = key + ("_book" if use_depth else "_trades")
            items = windows(check)
            result[label] = dict(simulation=check, checks=items, summary=rows[0])
            print(
                label,
                [(w["start"][11:16], w["confirmed"], round(w["net"], 2), w["open_at_end"]) for w in items],
                flush=True,
            )
            atomic_json(args.output, result)


if __name__ == "__main__":
    main()
