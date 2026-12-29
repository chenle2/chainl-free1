from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

from forward_depth_trial import ROOT as EXITS
from forward_margin_history import ROOT as LIVE
from forward_margin_history import SPEC as RISK
from forward_margin_orders import fees
from pilot_confirm_ticket import STEPS
from pilot_entry_memory import OUTPUT as QUOTES
from pilot_partial_depth import OUTPUT as PREVIOUS
from pilot_partial_depth import slices
from pilot_quote_duration import OUTPUT as MARKET
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import first_snapshot
from sim.partial_exit import quote_sequence
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.visible_entry import attempts, replay

OUTPUT = HOME / "quote-retries-218"
PLAN = OUTPUT.with_suffix(".json")
KEY = "9566a87eb5480c7f917201e510067e59b3ec7feefb6987821706fb4b3a998176"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/quote-retries-218")


def compare(start, entry, early, finish, sequence, markets, limits, variants):
    income = []
    observations = []
    requests = attempts(entry, early, start, 3, RISK["年龄"])
    for scale, exit_rate, strategy in product(SPEC["名义"], SPEC["退出量"], range(len(SPEC["执行"]))):
        profile = {
            "leverage": SPEC["杠杆"],
            "maintenance": SPEC["维护率"],
            "limit": scale * SPEC["资本"],
            "goal": RISK["净利润触发"],
            "share": SPEC["入场量"],
        }
        proposed = variants[scale]["orders"]
        schedule = (*SPEC["执行"][strategy], exit_rate)
        trace, result = replay(
            proposed, sequence, requests, markets, start, finish, fees(), STEPS, limits, profile, schedule
        )
        code = [start, scale, exit_rate, strategy]
        filled = [r for r in trace if r[5] > 0]
        extra = [r for r in filled if r[1] > 0]
        gross = sum(v[6] for v in filled)
        require(gross <= profile["limit"] + 1e-7, "成交金额超限")
        observations.append({"key": code, "steps": trace, "outcome": result})
        income.append(
            [
                *code,
                len(proposed),
                len({r[0] for r in filled}),
                len(filled),
                len(extra),
                gross,
                sum(r[6] for r in extra),
                result.get("error"),
                *[result.get(k) for k in ("gross", "fee", "funding", "net", "extraSeconds")],
            ]
        )
    return income, observations


def archive():
    reference = read(PREVIOUS / "ledger.json")
    funds = {
        tuple(r["key"]): r["outcome"] for r in reference if r["key"][2] == 2 and r["key"][4:6] == [0.05, 1]
    }
    frame = read(MARKET / "market.json")
    quotes = read(QUOTES / "quotes.json")
    all_rows = []
    records = []
    missing = []
    verified = 0
    for row, start, first, series, bars in slices():
        selected = [item for item in row["versions"] if item["key"][2] == 2 and item["key"][4:] == [0.05, 1]]
        require(len(selected) == 2, "缺少相同首单配置")
        variants = {item["key"][3]: item["orders"] for item in selected}
        if first is None or selected[0]["entry"] is None:
            missing.append(start)
            continue
        early = quotes[str(start)]
        entry, books = first_snapshot(early, list(series), start * 1000, RISK["年龄"], 90000)
        require(entry == selected[0]["entry"], "原始开仓报价发生变化")
        rows, observations = compare(start, books, early, first, series, bars, frame["rules"], variants)
        for observed in observations:
            _, scale, rate, variant = observed["key"]
            if variant != 0:
                continue
            before = next(r["key"] for r in selected if r["key"][3] == scale)
            old = funds[(*before, rate)]
            new = observed["outcome"]
            require(new["valid"] == old["valid"], "原始策略有效性不符")
            if old["valid"]:
                require(
                    old["finish"] == new["finish"]
                    and all(abs(old[f] - new[f]) < 1e-7 for f in ("net", "fee", "gross", "funding")),
                    "原始放大成交不能复算",
                )
            verified += 1
        records.extend(observations)
        all_rows.extend(rows)
    require(len(missing) == 2 and verified == 304, "对照期或缺失记录错位")
    fields = [
        "起点",
        "上限",
        "退出参与",
        "入场规则",
        "目标数",
        "成交合约",
        "成交次数",
        "追加次数",
        "名义额",
        "后续金额",
        "错误",
        "毛额",
        "手续费",
        "资金费",
        "净额",
        "额外等待",
    ]
    require(all(len(row) == len(fields) for row in all_rows), "字段不完整")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "events.csv", fields, all_rows)
    frozen(OUTPUT / "ledger.json", records)
    return verified, missing


def live(stamp):
    source = LIVE / str(stamp)
    extended = EXITS / str(stamp)
    first = read(source / "books-0.json")
    end = read(source / "books-60.json")
    snapshot = read(source / "history.json")
    decision = read(source / "orders.json")
    review = read(source / "review.json")
    shadow = read(extended / "results.json")
    require(
        review["paper"]
        and review["valid"]
        and review["start"] * 1000 > decision["published"]
        and decision["at"] == review["start"],
        "原版未通过核验",
    )
    require(
        all(digest(source / k) == h for k, h in review["files"].items())
        and all(digest(extended / k) == h for k, h in shadow["files"].items())
        and shadow["reference"] == digest(source / "review.json"),
        "原始观察资料变化",
    )
    entry = read(source / "shadow-books.json")["records"]
    exits = read(extended / "exit.json")["quotes"]
    opening = decision["at"]
    names = [r["symbol"] for r in decision["selected"]]
    initial, current = first_snapshot(entry, names, opening * 1000, RISK["年龄"], 90000)
    require(initial == first["received"] and current == first["books"], "独立入场报价不符")
    due = (opening + 3600) * 1000
    close, last = first_snapshot(exits, names, due, RISK["年龄"], 90000)
    require(close == end["received"] and last == end["books"], "独立退出报价不符")
    versions = {v["factor"]: v for v in decision["variants"] if v["leverage"] == 2}
    data = {}
    books = {}
    refs = {}
    for name in names:
        choice = extended if (extended / "receipts" / (name + ".json")).exists() else source
        file = choice / "receipts" / (name + ".json")
        record = read(file)
        require(record["start"] == opening and record["symbol"] == name, "行情归属有误")
        data[name] = (record["trade"], record["mark"], record["rates"])
        refs[str(file)] = digest(file)
        books[name] = quote_sequence(exits, name, last[name], due, RISK["年龄"], 90000)
    income, details = compare(
        opening, current, entry, end["received"], books, data, snapshot["terms"], versions
    )
    for r in details:
        _, scale, portion, mode = r["key"]
        if scale != 1.8 or mode != 0:
            continue
        old = next(
            v["result"]
            for v in shadow["rows"]
            if v["rule"] == "原版"
            and v["leverage"] == 2
            and v["mode"] == 1
            and v["mm"] == 0.05
            and v["share"] == portion
        )
        new = r["outcome"]
        require(
            old["valid"] == new["valid"] and (not old["valid"] or abs(old["net"] - new["net"]) < 1e-7),
            "独立基准偏差",
        )
    return {
        "paper": True,
        "t": stamp,
        "known": review["known"],
        "prior": digest(source / "review.json"),
        "parallel": digest(extended / "results.json"),
        "files": refs,
        "results": details,
        "replay": stamp == SPEC["复演"],
        "plan": KEY,
    }, income


def verify():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items()),
        "输入资料变化",
    )
    return {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/visible_entry.py"))}


def main():
    t = time.monotonic()
    meta = verify()
    path = OUTPUT / "proof.json"
    if not path.exists():
        total, gaps = archive()
        report, rows = live(SPEC["复演"])
        frozen(OUTPUT / "first.json", report)
        files = {f: digest(OUTPUT / f) for f in ("ledger.json", "events.csv", "first.json")}
        clock = time.time_ns() // 1000000
        require(clock < min(SPEC["时点"]) * 1000, "须在新观察前完成登记")
        frozen(
            path,
            {
                **meta,
                "files": files,
                "controls": total,
                "missing": gaps,
                "available": clock,
                "elapsed": time.monotonic() - t,
            },
        )
        print("基准复现", total, "历史样本", [(r[1:4], r[-2]) for r in rows if r[2] == 1])
    prior = read(path)
    require(
        all(prior[k] == v for k, v in meta.items())
        and all(digest(OUTPUT / f) == h for f, h in prior["files"].items()),
        "历史档案变化",
    )
    if sys.argv[1] == "historical":
        return
    stamp = int(sys.argv[1])
    require(stamp in SPEC["时点"] and prior["available"] < stamp * 1000, "非预设观察时点")
    study, rows = live(stamp)
    destination = ROOT / str(stamp) / "review.json"
    if not destination.exists():
        frozen(destination, {"result": study, "available": time.time_ns() // 1000000, "code": meta})
    old = read(destination)
    require(old["result"] == study and old["code"] == meta, "独立结果未通过复核")
    print("公开盘口补单核验", stamp, [(r[1:4], r[7], r[-2]) for r in rows if r[2] == 1])


if __name__ == "__main__":
    main()
