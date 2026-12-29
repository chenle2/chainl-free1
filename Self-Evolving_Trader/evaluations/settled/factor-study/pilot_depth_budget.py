from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from forward_margin_history import SPEC as POLICIES
from forward_margin_orders import fees
from pilot_confirm_ticket import STEPS, ideal, number
from pilot_quote_duration import FIRST, TERMS, cohort
from pilot_quote_duration import OUTPUT as INPUT
from pressure_audit import HOME

from sim.depth_budget import adapt_order_set, visible_samples
from sim.entry_memory import identifier
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.margin_quote import enlarged_book, settle_exposure, sized_orders
from sim.observed_top import allocate, first_snapshot
from sim.quote_recheck import book_window
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "depth-sized-184"
PLAN = OUTPUT.with_suffix(".json")
KEY = "dda854f2b545ad5ff9bba98e16f33956f175082da9632747facf132bed4bb639"
SPEC = read(PLAN)["design"]


def sources(state):
    prior = read(INPUT / "proof.json")
    require(all(digest(INPUT / k) == h for k, h in prior["files"].items()), "历史行情归档变化")
    frame = read(INPUT / "market.json")
    data = read(INPUT / "cohorts.json")
    records = {}
    file = OUTPUT / "before.json"
    require(len(data) == SPEC["时点数"], "历史时点数不同")
    if not file.exists():
        for r in data:
            until = (r["decision"] + 840) * 1000
            chosen = r["selected"]
            records[str(r["decision"])] = (
                book_window(state / "quotes.sqlite3", chosen, until - 1000 * SPEC["观察秒"], until)
                if chosen
                else []
            )
        frozen(file, records)
    market = {}
    for name in frame["symbols"]:
        with np.load(INPUT / "market" / (name + ".npz"), allow_pickle=False) as z:
            market[name] = (z["trade"], z["mark"], z["rates"].tolist())
    return frame, data, market, read(file)


def orders(saved, frame, market, prior):
    t = saved["decision"]
    index = (t - FIRST) // 60 + 13
    raw = []
    stats = {}
    for name in saved["selected"]:
        weight = frame["signals"][str(t)][name]
        bars, marks, _ = market[name]
        order, issue = ideal(
            name, number(weight), number(bars[index, 3]), number(marks[index, 3]), frame["rules"][name]
        )
        require(order and not issue, "原始价格不能复算")
        raw.append(order)
        stats[name] = visible_samples(prior[str(t)], order, (t + 840) * 1000, SPEC)
    return raw, stats


def execute(saved, frame, market, prior):
    t = saved["decision"]
    require(cohort(t, frame, market) == saved, "166轮实测报价不能复现")
    start = t + 900
    raw, observations = orders(saved, frame, market, prior)
    selected = saved["selected"]
    opening, initial = first_snapshot(frame["books"][str(t)], selected, start * 1000, SPEC["时效毫秒"], 90000)
    require(opening == saved.get("quote"), "首次报价变化")
    due = start + SPEC["时长"] * 60
    finish, exits = first_snapshot(
        frame["books"][str(t + 3600)], selected, due * 1000, SPEC["时效毫秒"], 90000
    )
    index = (start - FIRST) // 60
    path = {}
    if finish is not None:
        stop = (finish // 60000) - (FIRST // 60)
        path = {
            name: (bars[index:stop], mark[index:stop], rates)
            for name, (bars, mark, rates) in market.items()
            if name in selected
        }
    schedules = sized_orders(raw, frame["rules"], SPEC["仓位"], POLICIES["账户"], STEPS)
    original = {"at": start, "published": (t + 840) * 1000, "selected": raw, "decisions": {"原版": selected}}
    small = allocate(original, initial, TERMS, STEPS)["原版"] if opening is not None else None
    evidence = []
    summary = []
    same = {}
    for item in schedules:
        for mm in SPEC["压力率"]:
            for rule in range(len(SPEC["规则"])):
                plan = adapt_order_set(item, raw, frame["rules"], observations, rule, SPEC, STEPS)
                if rule == 8:
                    plan["orders"] = [
                        {**v, "budget": str(TERMS["单笔"])} if v in raw else v for v in plan["orders"]
                    ]
                key = [t, int((t - FIRST) // 3600 % 6), item["leverage"], item["factor"], mm, rule]
                record = {
                    "key": key,
                    "entry": opening,
                    "finish": finish,
                    "orders": plan,
                    "wallet": None,
                    "result": None,
                }
                status = "开仓截面缺失" if opening is None else "到期截面缺失" if finish is None else ""
                result = {}
                signature = None
                trades = []
                skipped = {}
                nominal = 0.0
                if opening is not None:
                    if rule == 0:
                        wallet = {
                            **small,
                            "leverage": item["leverage"],
                            "factor": item["factor"],
                            "maintenance": mm,
                            "margin": small["gross"] / item["leverage"],
                        }
                    else:
                        wallet = enlarged_book(plan, selected, initial, fees(), STEPS, mm)
                    record["wallet"] = wallet
                    signature = identifier(wallet["trades"])
                    trades = wallet["trades"]
                    skipped = wallet["skipped"]
                    nominal = wallet["gross"]
                    if rule == 0:
                        require(wallet["trades"] == saved["positions"]["trades"], "历史小额成交不一致")
                    if finish is not None:
                        terms = TERMS if rule == 0 else fees()
                        result = settle_exposure(
                            wallet, start, finish, path, exits, terms, POLICIES["净利润触发"]
                        )
                        record["result"] = result
                        if not result["valid"]:
                            status = result["error"]
                        else:
                            if (
                                rule == 0
                                and saved["closing"]["60"]["valid"]
                                and saved["closing"]["60"]["time"] == finish
                            ):
                                require(
                                    abs(result["net"] - saved["closing"]["60"]["net"]) < 1e-7, "小额净额差异"
                                )
                            unique = (signature, terms["日损"])
                            require(
                                abs(same.setdefault(unique, result["net"]) - result["net"]) < 1e-7,
                                "同样成交出现净额偏差",
                            )
                evidence.append(record)
                depths = sum(reason == "首档可见数量不足" for reason in skipped.values())
                under = sum(reason == "事前深度不足" for reason in skipped.values())
                summary.append(
                    [
                        *key,
                        opening,
                        finish,
                        status,
                        len(selected),
                        len(plan["orders"]),
                        len(trades),
                        nominal,
                        depths,
                        under,
                        signature,
                        *[result.get(f) for f in ("net", "gross", "fee", "funding", "minimum", "maximum")],
                    ]
                )
    return summary, {
        "decision": t,
        "observations": {k: len(v) for k, v in observations.items()},
        "versions": evidence,
    }


def main(state):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "登记资料变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/depth_budget.py"))}
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == h for k, h in saved["files"].items()),
            "归档发生变化",
        )
        print("已核实")
        return
    frame, records, market, prior = sources(state)
    rows = []
    ledger = []
    for r in records:
        metrics, entry = execute(r, frame, market, prior)
        rows.extend(metrics)
        ledger.append(entry)
    fields = [
        "时点",
        "相位",
        "杠杆",
        "上限",
        "维护率",
        "方案",
        "首报",
        "结束",
        "问题",
        "选币",
        "意向",
        "成交",
        "名义金额",
        "深度拒绝",
        "事前不足",
        "成交摘要",
        "净额",
        "毛收益",
        "手续费",
        "资金费",
        "最低",
        "最高",
    ]
    require(
        len(rows) == len(records) * len(SPEC["仓位"]) * len(SPEC["压力率"]) * len(SPEC["规则"])
        and all(len(r) == len(fields) for r in rows),
        "样本异常",
    )
    write_csv(OUTPUT / "events.csv", fields, rows)
    frozen(OUTPUT / "ledger.json", ledger)
    files = {k: digest(OUTPUT / k) for k in ("before.json", "events.csv", "ledger.json")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "plans": len(rows),
            "complete": sum(not row[8] for row in rows),
            "elapsed": time.monotonic() - start,
        },
    )
    print("盘口归因", len(rows), sum(not row[8] for row in rows), time.monotonic() - start)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
