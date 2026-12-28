from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import json
import math
from sim.feedback import Window, from_wallet, require, classify, stable_sum
from sim.group_ledger import read
from sim.regime_observation import digest
from pressure_audit import tab
from feedback_market_sources import restored

ROOT = Path("evaluations/live")


def sum_valid(row):
    values = list(row["pnl"].values())
    if row["invalid"] or not values or None in values:
        return None
    return stable_sum(values)


def originals(label, cutoff):
    records, issued = restored(label)
    data = {}
    inventory = []
    bins = defaultdict(dict)
    mismatch = []
    audit = Counter()

    def accept(group, name, d, location, signature, current):
        uid = group, name
        count = len(d["hours"])
        latest = d["hours"][-1]["end"] if count else int(d["first"])
        version = d["model"], int(d["first"])
        if uid in data:
            require(data[uid][1] == version, "同名策略混入其他版本")
        gaps = 0
        for row in d["hours"]:
            if int(row["end"]) > cutoff:
                continue
            net = sum_valid(row)
            if net is None:
                gaps += 1
                continue
            i = row["start"]
            prior = bins[uid].setdefault(i, net)
            if not math.isclose(prior, net, abs_tol=1.0e-6, rel_tol=1.0e-10):
                mismatch.append((uid, i))
        if not gaps and latest <= cutoff and "mark" in d and count:
            mark = d["mark"]["nav"]
            if None not in mark.values() and all(sum_valid(z) is not None for z in d["hours"]):
                require(
                    abs(stable_sum(mark.values()) - stable_sum(sum_valid(z) for z in d["hours"])) < 1.0e-5,
                    "期末与小时记录不符",
                )
                audit["期末核对"] += 1
        key = latest, count, -gaps, current, len(d["trades"])
        inventory.append(
            [group, name, location, signature, version[0], version[1], latest, count, gaps, len(d["trades"])]
        )
        if uid not in data or data[uid][0] < key:
            data[uid] = key, version, d, signature

    for f in sorted(ROOT.rglob("paper.json")):
        if "feedback" in f.parts:
            continue
        parts = f.relative_to(ROOT).parts
        group = "single" if parts[0] == "evidence" or parts[0].startswith("closing-") else parts[0]
        raw = f.read_bytes()
        accept(group, f.parent.name, json.loads(raw), str(f.relative_to(ROOT)), sha256(raw).hexdigest(), 0)
    for item in records["accounts"]:
        accept(item["group"], item["name"], item["account"], "cl-pve", item["stamp"], 1)
    require(not mismatch, "同版本同小时收益冲突")
    result = {}
    positions = []
    raw_trades = []
    forecasts = {}
    for (group, name), (rank, version, d, checksum) in sorted(data.items()):
        series, asset, pending = from_wallet(d, cutoff, (issued + 999) // 1000)
        require(all(z.start >= d["first"] and z.end <= cutoff for z in series.values()), "时点超出范围")
        if not series:
            continue
        require(
            all(not r.valid or abs(r.net - bins[group, name][t]) < 1.0e-6 for t, r in series.items()),
            "原始账户复核不符",
        )
        forecasts[group, name] = {
            int(z["boundary"]): z
            for z in d["forecasts"]
            if z["issued"] <= z["boundary"] and z["input_end"] <= z["issued"]
        }
        result[group, name] = series
        positions.extend([[group, name, *x] for x in asset])
        audit["未到期成交"] += len(pending)
        openings = 0
        for v in d["trades"]:
            hour = int(v["ts"]) // 3600000 * 3600
            record = series.get(hour)
            status = "未到期" if record is None else ("已核对" if record.valid else "行情缺失")
            if record and record.valid:
                openings += 1
            raw_trades.append(
                [
                    group,
                    name,
                    hour,
                    int(v["ts"]),
                    v["symbol"],
                    float(v["quantity"]),
                    float(v["price"]),
                    float(v["fee"]),
                    float(v.get("realized") or 0.0),
                    status,
                ]
            )
        require(openings == sum(row.count for row in series.values() if row.valid), "已完成交易数不符")
        audit["未计入缺口"] += sum(not row.valid for row in series.values())
        audit["原始策略"] += 1
        audit["唯一小时"] += len(series)
    audit["来源个数"] = len(inventory)
    audit["重复时点"] = sum(min(r[7], max(0, (cutoff - r[5]) // 3600)) for r in inventory) - sum(
        len(group) for group in result.values()
    )
    return result, forecasts, inventory, positions, raw_trades, audit


def rotation_files(cutoff):
    sources = []
    for label in ["confirmed-rotation", "shared-paper", "ratio-paper"]:
        eligible = [
            p
            for p in (ROOT / label / "outcomes").glob("*")
            if p.is_dir() and p.name.isdigit() and int(p.name) <= cutoff
        ]
        if eligible:
            sources.append((label, max(eligible, key=lambda p: int(p.name))))
    tail = ROOT / "late-checks" / "original-hour"
    if (tail / "receipt.json").exists() and read(tail / "receipt.json")["ends"] <= cutoff:
        sources.append(("late-checks", tail))
    return sources


def rotations(cutoff, received):
    hours = defaultdict(dict)
    proof = {}
    positions = []
    for group, area in rotation_files(cutoff):
        doc = area / ("report.json" if group in ("ratio-paper", "shared-paper") else "receipt.json")
        s = read(doc)
        require(
            all(digest(area / k) == h for k, h in s.get("files", s.get("tables", {})).items()),
            "轮换来源有更改",
        )
        proof[str(doc.relative_to(ROOT))] = digest(doc)
        num = group == "ratio-paper"
        shared = group == "shared-paper"
        start = "时刻" if num else ("整点" if shared else "起点")
        revenue = "本小时" if num else "净收益"
        accounts = tab(area / "hours.csv")
        details = tab(area / ("assets.csv" if shared else "coins.csv"))
        revenue_key = "净额" if num else "净收益"
        key = ["账户", "强度"] if num else (["账户"] if shared else ["模型", "延迟", "复投"])
        timing = "执行时点" if num or shared else "时点"
        settled = details.groupby([start, *key])[revenue_key].sum()
        tally = 0.0
        for row in accounts.to_dict("records"):
            t = int(row[start])
            if t + 3600 > cutoff:
                continue
            ident = tuple(row[n] for n in key)
            name = "-".join(str(n) for n in ident)
            net = row[revenue]
            require(t not in hours[group, name], "重复计量")
            require(
                abs(settled[(t, *ident)] - net) < 1.0e-6 and abs(row["期末"] - row["期初"] - net) < 1.0e-6,
                "轮换费用不符",
            )
            market = float(row["行情"])
            when = float(row[timing])
            fees = -float(row["手续费"])
            funding = -float(row["资金费"])
            count = int(row.get("合约成交数", row.get("成交合约", row.get("成交数", 0))))
            gross = float(row.get("换手金额", 0.0))
            valid = True
            cause = classify(net, fees, funding, market, when, valid)
            hours[group, name][t] = Window(
                t, t + 3600, net, fees, funding, count, gross, valid, cause, received
            )
            tally += net
        require(
            abs(tally - details.loc[details[start] + 3600 <= cutoff, revenue_key].sum()) < 1.0e-5,
            "交易对与账户净额不符",
        )
        for v in details.to_dict("records"):
            if v[start] + 3600 > cutoff:
                continue
            if not v[revenue_key] and not v["成交量"] and not v["未成交" if shared else "未完成"]:
                continue
            positions.append(
                [
                    group,
                    "-".join(str(v[k]) for k in key),
                    int(v[start]),
                    v["合约"],
                    v[revenue_key],
                    v["行情"],
                    v[timing],
                    v.get("滑点", v.get("价差滑点")),
                    v["手续费"],
                    v["资金费"],
                    v["成交量"],
                    int(v["未成交" if shared else "未完成"]),
                ]
            )
    return dict(hours), positions, proof
