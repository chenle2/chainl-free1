from pathlib import Path
from math import fsum, isclose
from collections import defaultdict
import csv, json, re, sys
from sim.group_ledger import read
from sim.reconcile import recompute
from sim.live_table import write
from sim.valuation_intervals import totals
from sim.attribution import compare
from sim.basket import timestamp, utc

root = Path("evaluations/live")


def labels():
    import web

    body = (Path(web.__file__).parent / "static/monitor.html").read_text()
    lookup = json.loads(re.search(r"const accountNames=(\{.+\});", body)[1])
    for group, noun in (("momentum", "动量"), ("volatility", "波动率")):
        for kind, title in (
            ("selloff-", "普跌减仓"),
            ("direction-blend-", "方向切换"),
            ("direction-selloff-", "减仓优先"),
            ("direction-first-selloff-", "方向优先"),
        ):
            lookup[kind + group] = noun + " · " + title
    return lookup


def describe(key, family, lookup):
    if family == "relative":
        noun = "动量" if key.endswith("momentum") else "波动率"
        variant = (
            "多空与空头择优"
            if key.startswith("choice-")
            else "向多空组合调整"
            if key.startswith("relative-")
            else "原分批组合"
        )
        return noun + " · " + variant
    if family not in ("adaptive", "staggered"):
        return lookup[key]
    noun = "动量" if key.endswith("momentum") else "波动率"
    action = next(
        (
            label
            for prefix, label in (
                ("adaptive-6h-", "6 小时分批"),
                ("adaptive-12h-", "12 小时分批"),
                ("adaptive-", "48 小时更新"),
            )
            if key.startswith(prefix)
        ),
        "固定 25%",
    )
    return noun + " · " + action


def calculate(tag, source):
    named = labels()
    collections = (
        ("legacy", "原账户", 24, root / "evidence" / tag if source is None else source),
        (
            "aligned",
            "同步模拟",
            29,
            root / "aligned/evidence" / tag if source is None else source / "synchronized",
        ),
        ("adaptive", "占比对照", 4, root / "adaptive"),
        ("staggered", "分批对照", 8, root / "staggered"),
    )
    if (root / "relative/status.json").exists():
        collections = collections + (("relative", "相对收益对照", 6, root / "relative"),)
    missing_at = 1798286400
    unavailable = []
    batches = []
    markets = {}
    stops = set()
    for key, tagname, count, folder in collections:
        group = sorted(p.parent.name for p in folder.glob("*/paper.json"))
        assert len(group) == count
        allruns = {}
        endings = set()
        for name in group:
            d = recompute(folder, name)
            assert not d["invalid"] and not d["deferred"] and d["capital"] == 10000.0
            since = timestamp(d["first"])
            stop = since + 3600 * d["completed"]
            holes = d["completed"] - d["valid"]
            if holes:
                assert key == "legacy" and name.startswith(("hour-", "paired-"))
                if stop == missing_at:
                    assert holes == 1 and d["hourly_net"][-1] is None
                    unavailable.append(name)
                    continue
                assert holes == 2 and len(d["combined"]) == 1
                assert (
                    d["combined"][0]["start"] == missing_at - 3600
                    and d["combined"][0]["end"] == missing_at + 3600
                )
                totals(d["hourly_net"], d["combined"], 0, d["completed"], d["capital"])
            stops.add(stop)
            endings.add(stop)
            allruns[name] = d
        assert len(endings) == 1
        begin = max(timestamp(z["first"]) for z in allruns.values())
        records = []
        for name, d in allruns.items():
            state = read(folder / name / "paper.json")
            offset = (begin - state["first"]) // 3600
            pnl = d["hourly_net"][offset:]
            assert len(pnl) == (stop - begin) // 3600
            bills = defaultdict(float)
            funding = defaultdict(float)
            count_trades = defaultdict(int)
            for fill in state["trades"]:
                t = fill["ts"] // 3600000 * 3600
                bills[t] += fill["fee"]
                count_trades[t] += 1
            for f in state["charges"]:
                funding[f["time"]] += fsum(f["amounts"].values())
            merged = [
                dict(start=v["start"], end=v["end"], index=v["index"] - offset, net=round(v["net"], 9))
                for v in d.get("combined", [])
                if v["start"] >= begin
            ]
            records.append(
                dict(
                    combined=merged,
                    group=key,
                    name=name,
                    label=describe(name, key, named),
                    pnl=pnl,
                    fee=[bills[t] for t in range(begin, stop, 3600)],
                    funding=[funding[t] for t in range(begin, stop, 3600)],
                    n=[count_trades[t] for t in range(begin, stop, 3600)],
                )
            )
        markets[key] = folder
        batches.append(dict(batch=key, label=tagname, start=begin, rows=records))
    original = [b for b in batches if b["batch"] != "relative"]
    common = max(t["start"] for t in original)
    finish = min(stops)
    assert len(stops) == 1 or (
        max(stops) - finish == 3600 and max(stops) == timestamp("2026-12-27T02:00:00Z")
    )
    for row in batches:
        for item in row["rows"]:
            for k in ("pnl", "fee", "funding", "n"):
                item[k] = item[k][: (finish - row["start"]) // 3600]
    groups_to_check = [("by-start", None, original), ("same-clock", common, original)]
    if len(batches) > len(original):
        groups_to_check.extend(
            [("all-by-start", None, batches), ("all-clock", max(t["start"] for t in batches), batches)]
        )
    for variant, origin, selection in groups_to_check:
        summary = []
        for item in selection:
            begin = item["start"] if origin is None else origin
            if begin >= finish:
                continue
            offset = (begin - item["start"]) // 3600
            rates, detail = compare(markets[item["batch"]], [v["name"] for v in item["rows"]], begin, finish)
            raw = {row[0]: row for row in rates}
            for row in item["rows"]:
                pnl = row["pnl"][offset:]
                expense = raw[row["name"]]
                total, rate, dd = totals(row["pnl"], row["combined"], offset, len(pnl), 10000.0)
                assert isclose(expense[-1], rate, abs_tol=1e-6)
                assert isclose(expense[9], fsum(row["fee"][offset:]), abs_tol=1e-6)
                assert isclose(expense[10], fsum(row["funding"][offset:]), abs_tol=1e-6)
                assert expense[4] == sum(row["n"][offset:])
                summary.append(
                    [
                        item["label"],
                        row["label"],
                        row["name"],
                        utc(begin),
                        utc(finish),
                        len(pnl),
                        rate,
                        total,
                        dd,
                        expense[4],
                        expense[9],
                        expense[10],
                        expense[11],
                        expense[5],
                        expense[7],
                    ]
                )
        if not summary:
            continue
        keyfunc = (lambda r: -r[6]) if origin else (lambda r: (r[3], -r[6]))
        ordered = sorted(summary, key=keyfunc)
        ordered = [[round(x, 8) if isinstance(x, float) else x for x in r] for r in ordered]
        write(
            root / (variant + ".csv"),
            [
                "批次",
                "策略",
                "模型标识",
                "起始 UTC",
                "截止 UTC（不含）",
                "共同小时数",
                "每小时净收益 USDT",
                "累计净收益 USDT",
                "以一万本金计算最大回撤 %",
                "已结算区间成交数",
                "手续费 USDT",
                "资金费净支出 USDT",
                "预计退出成本变化 USDT",
                "未留存盘口成交数",
                "可核实的价差和滑点 USDT",
            ],
            ordered,
        )
        print(variant, len(ordered), len(pnl), [(r[0], r[1], round(r[6], 4)) for r in ordered[:3]])
    if finish == missing_at:
        assert len(unavailable) == 8
    elif finish > missing_at:
        assert sum(len(r["combined"]) for r in batches[0]["rows"]) == 8
    output = dict(
        batches=batches,
        stop=finish,
        unavailable=len(unavailable),
        missing_boundary=missing_at,
        skipped=["ridge-mix", "ridge-short"],
    )
    summaries = [
        [b["label"], r["label"], r["name"], utc(w["start"]), utc(w["end"]), w["net"], w["net"] / 2]
        for b in batches
        for r in b["rows"]
        for w in r["combined"]
    ]
    write(
        root / "combined-hours.csv",
        ["批次", "策略", "模型", "开始 UTC", "截止 UTC", "两小时累计净收益", "时均净收益"],
        summaries,
    )
    (root / "intervals.json").write_text(
        json.dumps(output, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    )
    return output


if __name__ == "__main__":
    calculate(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None)
