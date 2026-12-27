from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp
from .rate_fit import rank
from .rate_eval import evaluate


def candidates(folder, capital):
    with np.load(folder / "fit.npz", allow_pickle=False) as raw:
        scores = rank(raw["time"], raw["data"], raw["hours"], capital)
    names = json.loads((folder / "rules.json").read_text())
    grouped = defaultdict(list)
    for i, r in enumerate(names):
        grouped[(r["factor"], r["mode"], r["direction"])].append(i)
    result = {}
    for mode in ("both", "long", "short"):
        peers = []
        for (key, kind, direction), idx in grouped.items():
            if mode != kind:
                continue
            v = scores["score"][idx]
            if not np.isfinite(v).any():
                continue
            center = np.median(scores["speed"][idx])
            top = idx[int(np.argmax(v))]
            peers.append((float(0.4 * v.max() + 0.6 * center), top))
        peers.sort(reverse=True)
        if not peers:
            continue
        used = set()
        selected = []
        for score, index in peers:
            if names[index]["factor"] in used:
                continue
            used.add(names[index]["factor"])
            selected.append(names[index])
        result[mode + "_family"] = selected[:4]
        i = max((i for i, r in enumerate(names) if r["mode"] == mode), key=lambda j: scores["score"][j])
        result[mode + "_leader"] = [names[i]]
    if "both_family" in result and "short_family" in result and "long_family" in result:
        result["blend"] = result["both_family"] + result["long_family"][:2] + result["short_family"][:2]
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    frozen = json.loads((args.folder / "frozen.json").read_text())
    models = candidates(args.folder, frozen["capital"])
    atomic_json(args.folder / "diversified.json", models)
    results = evaluate(args.state, frozen, timestamp(frozen["cutoff"]), args.end, models)
    atomic_json(args.folder / "diversified-evaluation.json", results)
    for name, metrics in results.items():
        print(
            name,
            "rate standard/stress/later",
            *[round(v["usdt_per_hour"], 4) for v in metrics.values()],
            "drawdown",
            round(metrics["standard"]["max_dd_pct"], 2),
        )


if __name__ == "__main__":
    main()
