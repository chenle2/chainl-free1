from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp
from .liquid_panel import liquid_market
from .rate_fit import month_edges


def augment(pool, daily, rules, count, first, stop):
    history = defaultdict(dict)
    for item in daily.values():
        for stamp, volume in item["dates"]:
            old = history[item["symbol"]].setdefault(stamp, volume)
            if old != volume:
                raise ValueError("相同合约交易额冲突")
    records = []
    extra = []
    ranking = []
    for old in pool["cohorts"]:
        boundary = timestamp(old["asof"])
        if not first <= boundary < stop:
            continue
        if timestamp(old["source_end"]) != boundary - 86400 or len(old["symbols"]) < count:
            raise ValueError("历史排名日期或数量异常")
        values = dict(zip(old["symbols"], old["volume"], strict=True))
        for symbol, days in history.items():
            if symbol in pool["meta"] or boundary - 91 * 86400 not in days:
                continue
            window = [days.get(boundary - j * 86400, 0.0) for j in range(2, 32)]
            if min(window) > 0:
                values[symbol] = median(window)
        names = sorted(values, key=lambda s: (-values[s], s))[:count]
        added = [s for s in names if s not in old["symbols"]]
        excluded = [s for s in old["symbols"][:count] if s not in names]
        ranking.append(dict(old, symbols=names, volume=[values[s] for s in names]))
        extra.append(dict(old, symbols=added, volume=[values[s] for s in added]))
        if added:
            records.append(dict(asof=old["asof"], added=added, removed=excluded))
    selected = {s: rules[s] for item in extra for s in item["symbols"]}
    adjusted = dict(pool, cohorts=ranking, meta={**pool["meta"], **selected}, restored=records)
    return adjusted, dict(cohorts=extra, meta=selected, failed=[])


def join(base, supplement, adjusted, output, start, stop, count):
    merged = {}
    schedules = {}
    for path in (base, supplement):
        bounds = json.loads((path / "bars.json").read_text())
        with np.load(path / "panel.npz", allow_pickle=False) as arrays:
            for index, name in enumerate(sorted(bounds)):
                if name in schedules:
                    raise ValueError(f"{name} 存在重复行情")
                schedules[name] = bounds[name]
                fields = [arrays[f"s{index}_{suffix}"] for suffix in ("price", "volume", "carry")]
                if not all(v.shape[-1] == bounds[name]["bars"] for v in fields):
                    raise ValueError(f"{name} 记录数不一致")
                merged[name] = fields
    package = {}
    for index, name in enumerate(sorted(schedules)):
        spec = schedules[name]
        price, size, funding = merged[name]
        expiration = adjusted["meta"][name]["delivery"]
        if spec["end"] >= expiration and spec["end"] + 3600 < stop:
            pad = (stop - spec["end"] - 3600) // 3600
            price = np.pad(price, ((0, 0), (0, pad)), mode="edge")
            size = np.pad(size, ((0, 0), (0, pad)))
            funding = np.pad(funding, (0, pad))
            spec.update(end=stop - 3600, bars=spec["bars"] + pad, inactive=pad)
        for suffix, field in zip(("price", "volume", "carry"), (price, size, funding)):
            package[f"s{index}_{suffix}"] = field
    output.mkdir(exist_ok=True, parents=True)
    atomic_json(output / "pool.json", adjusted)
    atomic_json(output / "bars.json", schedules)
    tmp = output / "panel.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f, **package)
    tmp.replace(output / "panel.npz")
    for left, right in month_edges(start, stop):
        market = liquid_market(output, left, right, count)
        if len(set(market.panel.symbols)) != count or np.any(market.panel.funding[~market.live] != 0):
            raise ValueError("历史合约集合或结算日期错误")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--daily", type=Path, required=True)
    cli.add_argument("--rules", type=Path, required=True)
    cli.add_argument("--extra", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--count", type=int, default=20)
    cli.add_argument("--prepare", action="store_true")
    args = cli.parse_args()
    source = json.loads((args.base / "pool.json").read_text())
    daily = json.loads(args.daily.read_text())
    rules = json.loads(args.rules.read_text())
    pool, extra = augment(source, daily, rules, args.count, args.start, args.end)
    if args.prepare:
        args.extra.mkdir(parents=True, exist_ok=True)
        atomic_json(args.extra / "pool.json", extra)
        return
    join(args.base, args.extra, pool, args.output, args.start, args.end, args.count)
    print("months", len(pool["cohorts"]), "changes", len(pool["restored"]), "added", sorted(extra["meta"]))


if __name__ == "__main__":
    main()
