from __future__ import annotations

import json
from pathlib import Path

from .feedback import require, stable_sum
from .group_ledger import read
from .study_snapshot import inspected

LAB = Path("settled/factor-study/iteration/minute-fills/pressure-gain")


def scenarios(root):
    plans = root / LAB
    previous = plans / "public-forecast-147.json"
    current = plans / "forward-top-161.json"
    if previous.is_file():
        for stamp in read(previous)["design"]["时点"]:
            yield previous, root / "live" / "public-forecast-147" / str(stamp), stamp
    if current.is_file():
        yield current, root / "live" / "forward-top-161", read(current)["design"]["时点"]


def documents(path, asof):
    proof = path / "proof.json"
    if not proof.is_file():
        proof = path / "interim.json"
    if not proof.is_file():
        return {}
    cert = read(proof)
    plan = json.loads(inspected(path.with_suffix(".json"), cert["plan"]))
    if plan["issued_ms"] > asof:
        return {}
    return {name: json.loads(inspected(path / name, h)) for name, h in cert["files"].items()}


def diagnostic_rows(base, paths, asof):
    rows = []
    for name, record in paths.items():
        if not name.endswith("/result.json"):
            continue
        stamp, minutes, _ = name.split("/")
        minutes = int(minutes)
        prefix = f"{stamp}/{minutes}"
        require(record["diagnostic"] and not record["real"], "混入非诊断数据")
        require(record["minutes"] == minutes and int(stamp) + 900 == record["start"], "估值时点错位")
        earlier = base.get(f"{stamp}/diagnostic-{minutes}.json")
        if earlier is not None:
            require(earlier["diagnostic"] and not earlier["accepted"], "不允许作为原始验收")
            require(earlier["first"]["time"] == record["end"], "早期报价不一致")
            require(abs(earlier["first"]["accounts"]["原版"]["net"] - record["net"]) < 1e-7, "早期损益不一致")
            collection = base
            scope = stamp
            range_ = earlier["sensitivity"]["原版"]["net"]
            matched = earlier["matched"]
        else:
            require(minutes in (180, 360), "缺少早期报价证明")
            collection = paths
            scope = prefix
            range_ = None
            matched = None
        timing = collection[f"{scope}/{'quotes' if earlier is None else 'series'}.json"]
        observed = max(
            int(timing.get("captured", timing.get("time", 0))),
            *(int(collection[f"{scope}/receipts/{v['symbol']}.json"]["received"]) for v in record["legs"]),
        )
        if max(observed, record["end"]) > asof:
            continue
        net = stable_sum(v["net"] for v in record["legs"])
        require(abs(net - record["net"]) < 1e-7, "逐仓估算未对齐")
        if range_ is not None:
            require(range_[0] - 1e-8 <= net <= range_[1] + 1e-8, "估算未落在报价范围内")
        rows.append(
            {
                "start": record["start"],
                "minutes": minutes,
                "end": record["end"],
                "net": net,
                "range": range_,
                "samples": matched,
                "diagnostic": True,
                "stops": [
                    {"symbol": v["symbol"], "at": v["closed"]} for v in record["legs"] if v["protected"]
                ],
            }
        )
    require(len({(r["start"], r["minutes"]) for r in rows}) == len(rows), "重复诊断时点")
    return sorted(rows, key=lambda r: (r["start"], r["minutes"]))


def diagnostics(root, asof):
    prior = documents(root / LAB / "book-fallback-159", asof)
    paths = documents(root / LAB / "holding-path-162", asof)
    if not paths:
        return []
    return diagnostic_rows(prior, paths, asof)
