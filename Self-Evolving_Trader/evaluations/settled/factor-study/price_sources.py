from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from sim.group_ledger import frozen, read

E = Path("evaluations")
OUT = E / "settled/factor-study"


def catalog(first, last, label):
    table = []
    sources = {}
    totals = defaultdict(int)
    for group in ("depth-check", "tape-check"):
        for folder in sorted(E.rglob(group)):
            for path in sorted(folder.glob("*.json")):
                if not first <= path.stem[-10:] < last:
                    continue
                data = read(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if data.get("url"):
                    assert data["url"].startswith("https://data.binance.vision/data/futures/um/")
                    assert len(data["sha256"]) == 64
                    origin = sources.setdefault(data["url"], data["sha256"])
                    assert origin == data["sha256"]
                times = sum(len(k.get("slots", {})) for k in data["orders"])
                quantity = path.stat().st_size
                table.append(
                    [
                        str(path),
                        group,
                        digest,
                        quantity,
                        data.get("url"),
                        data["sha256"],
                        len(data["orders"]),
                        times,
                    ]
                )
                totals[group] += 1
                totals["bytes"] += quantity
                totals["order_times"] += len(data["orders"])
    report = dict(
        first=first,
        until=last,
        archives=len(sources),
        totals=totals,
        columns=[
            "文件",
            "数据类型",
            "本地摘要",
            "字节数",
            "来源",
            "原始归档摘要",
            "成交时点",
            "已提取快照数",
        ],
        files=table,
    )
    frozen(OUT / (label + ".json"), report)
    print("prices", len(table), len(sources), dict(totals), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("begin")
    cli.add_argument("stop")
    cli.add_argument("tag")
    args = cli.parse_args()
    catalog(args.begin, args.stop, args.tag)
