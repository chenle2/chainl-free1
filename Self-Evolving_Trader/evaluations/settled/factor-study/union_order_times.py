from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from microstructure.watch import atomic_json

ROOT = Path("evaluations/settled/carry-share/execution")


def combine(sources, target):
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in [target, *sources]):
        raise ValueError("来源不得包含路径")
    data = defaultdict(dict)
    proof = {}
    for key in sources:
        path = ROOT / (key + ".json")
        proof[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        day_data = json.loads(path.read_text())
        for label, orders in day_data.items():
            for order in orders:
                strategy, stamp, name, delta, price = order
                assert label == name + "_" + stamp[:10] and delta != 0 and price > 0
                cursor = (stamp, delta > 0)
                prior = data[label].get(cursor)
                if not prior or abs(delta) > abs(prior[3]):
                    data[label][cursor] = order
    output = {key: list(v.values()) for key, v in sorted(data.items(), key=lambda x: (x[0][-10:], x[0]))}
    path = ROOT / (target + ".json")
    if path.exists() and json.loads(path.read_text()) != output:
        raise ValueError("合并列表已冻结")
    atomic_json(path, output)
    atomic_json(ROOT / (target + "-sources.json"), proof)
    print("input", len(sources), "days", len(data), "requested", sum(map(len, output.values())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("destination")
    cli.add_argument("sources", nargs="+")
    args = cli.parse_args()
    combine(args.sources, args.destination)
