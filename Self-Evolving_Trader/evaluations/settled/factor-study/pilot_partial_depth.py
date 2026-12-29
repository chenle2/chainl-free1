from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from forward_margin_history import SPEC as POLICY
from forward_margin_orders import fees
from pilot_depth_budget import OUTPUT as PRIOR
from pilot_quote_duration import FIRST, TERMS
from pilot_quote_duration import OUTPUT as MARKET
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import first_snapshot
from sim.partial_exit import partial_exit, quote_sequence
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "partial-depth-exit-185"
PLAN = OUTPUT.with_suffix(".json")
KEY = "7f578b778fded01f1588de3e836b990b0f35502fc5655040f3d7379b2a1ac38a"
SPEC = read(PLAN)["design"]


def slices():
    data = read(MARKET / "market.json")
    records = read(MARKET / "cohorts.json")
    source = read(MARKET / "proof.json")
    old = read(PRIOR / "proof.json")
    require(
        all(digest(MARKET / f) == v for f, v in source["files"].items())
        and all(digest(PRIOR / f) == v for f, v in old["files"].items()),
        "盘口来源改变",
    )
    ledger = read(PRIOR / "ledger.json")
    require(len(records) == len(ledger) == SPEC["时点数"], "起点数量不符")
    prices = {}
    for name in data["symbols"]:
        with np.load(MARKET / "market" / (name + ".npz"), allow_pickle=False) as z:
            prices[name] = z["trade"], z["mark"], z["rates"].tolist()
    for base, r in zip(records, ledger, strict=True):
        t = r["decision"]
        require(t == base["decision"], "决策顺序有误")
        start = t + 900
        first = (start + 3600) * 1000
        n = SPEC["期限秒"] * 1000
        rows = data["books"][str(t + 3600)]
        stamp, books = first_snapshot(rows, base["selected"], first, SPEC["时效毫秒"], n)
        choices = {k: quote_sequence(rows, k, q, first, SPEC["时效毫秒"], n) for k, q in books.items()}
        i = (start - FIRST) // 60
        observed = {
            name: (prices[name][0][i : i + 62], prices[name][1][i : i + 62], prices[name][2])
            for name in books
        }
        yield r, start, stamp, choices, observed


def recalculate():
    events = []
    results = []
    checked = 0
    for record, t, first, books, bars in slices():
        for v in record["versions"]:
            require(v["finish"] == first and v["key"][0] + 900 == t, "到期时点不一致")
            wallet = v["wallet"]
            for rate in SPEC["参与比例"]:
                key = [*v["key"], rate]
                if first is None or wallet is None:
                    outcome = {"valid": False, "error": "到期截面缺失" if first is None else "开仓截面缺失"}
                else:
                    terms = TERMS if v["key"][-1] == 0 else fees()
                    outcome = partial_exit(wallet, t, bars, books, first, terms, POLICY["净利润触发"], rate)
                ref = v["result"]
                if ref and ref["valid"] and rate == 1:
                    require(outcome["valid"], "原有效结算不能复现")
                    require(
                        outcome["finish"] == first
                        and all(abs(outcome[k] - ref[k]) < 1e-7 for k in ("gross", "fee", "funding", "net")),
                        "原始整笔交易结果变化",
                    )
                    checked += 1
                previous = ref["net"] if ref and ref["valid"] else None
                events.append(
                    [
                        *key,
                        first,
                        previous,
                        outcome.get("error"),
                        len(wallet["trades"]) if wallet else None,
                        wallet["gross"] if wallet else None,
                        *[
                            outcome.get(k)
                            for k in (
                                "finish",
                                "delay",
                                "batches",
                                "gross",
                                "fee",
                                "funding",
                                "net",
                                "perHour",
                            )
                        ],
                    ]
                )
                results.append({"key": key, "outcome": outcome})
    return events, results, checked


def compare(events):
    methods = SPEC["主要方案"]
    report = []
    for portion in SPEC["参与比例"]:
        cases = [
            v
            for v in events
            if v[2] == SPEC["主杠杆"]
            and v[3] == SPEC["主上限"]
            and v[4] == SPEC["压力率"]
            and v[6] == portion
        ]
        for phase in range(6):
            samples = [v for v in cases if v[1] == phase]
            target = [{v[0]: v for v in samples if v[5] == m} for m in methods]
            times = sorted(target[0])
            require(len(times) == 13 and all(sorted(d) == times for d in target), "相同起点未配齐")
            common = [k for k in times if all(not d[k][9] for d in target)]
            for method, entries in zip(methods, target, strict=True):
                active = [entries[k] for k in common]
                amount = sum(r[-2] for r in active)
                all_settled = len(times) == len(active)
                hours = (
                    (max((d[times[-1]][12] for d in target), default=0) / 1000 - times[0] - 900) / 3600
                    if all_settled
                    else None
                )
                report.append(
                    [
                        portion,
                        phase,
                        method,
                        len(times),
                        len(common),
                        sum(v[10] for v in active),
                        amount if active else None,
                        hours,
                        amount / hours if hours else None,
                    ]
                )
    return report


def main():
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "冻结输入有误",
    )
    file = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/partial_exit.py"))}
    if file.exists():
        cert = read(file)
        require(
            all(cert[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in cert["files"].items()),
            "结果变化",
        )
        return
    events, ledger, checked = recalculate()
    require(checked == read(PRIOR / "proof.json")["complete"], "已对齐样本不完整")
    groups = compare(events)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = [
        "时点",
        "相位",
        "杠杆",
        "上限",
        "维护率",
        "方案",
        "参与比例",
        "首报",
        "原净额",
        "问题",
        "开仓",
        "名义额",
        "完结",
        "延迟秒",
        "到期笔数",
        "毛额",
        "手续费",
        "资金费",
        "净额",
        "每小时",
    ]
    require(all(len(v) == len(header) for v in events), "列名不匹配")
    write_csv(OUTPUT / "events.csv", header, events)
    write_csv(
        OUTPUT / "phases.csv",
        ["参与比例", "相位", "方案", "起点", "共同完结", "交易数", "配对净额", "小时", "共同每小时"],
        groups,
    )
    frozen(OUTPUT / "ledger.json", ledger)
    files = {k: digest(OUTPUT / k) for k in ("events.csv", "phases.csv", "ledger.json")}
    reasons = dict(Counter(v[9] or "已结清" for v in events))
    frozen(
        file,
        {**meta, "files": files, "matched": checked, "issues": reasons, "elapsed": time.monotonic() - start},
    )
    print("已复现", checked, "分批核验", reasons)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数异常")
    main()
