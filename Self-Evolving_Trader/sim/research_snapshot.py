from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from microstructure.watch import atomic_json
from .advice_review import compile_actions
from .group_ledger import read
from .regime_policy import RULES
from .regime_grade import check_forecast
from .regime_observation import digest


TABLES = {
    "time-shifts.csv": "lag",
    "arrival.csv": "lag",
    "attribution.csv": "regimes",
    "contract-diff.csv": "regimes",
    "decisions.csv": "experience",
    "edits.csv": "experience",
    "losses.csv": "diagnosis",
    "intervals.csv": "diagnosis",
    "contracts.csv": "diagnosis",
    "strategies.csv": "diagnosis",
    "regime-outcomes.csv": "diagnosis",
    "paired.csv": "revisions",
    "legacy-method.csv": "revisions",
    "prospective.csv": "experience",
    "marginal.csv": "marginal",
    "hourly.csv": "conditional",
    "results.csv": "retention",
    "periods.csv": "retention",
    "changes.csv": "retention",
    "scores.csv": "regimes",
}


def check_ledger(record, identity, start):
    summary = record["summary"]
    rows = record["rows"]
    if summary != identity or record["through"] != start or len(rows) != identity["intervals"]:
        raise ValueError("结算时间、净值或账户明细不一致")
    if len(rows) and (rows[-1]["end"] != start or rows[0]["start"] != start - summary["hours"] * 3600):
        raise ValueError("结算日期范围不一致")
    if any(x["end"] != y["start"] for x, y in zip(rows, rows[1:])):
        raise ValueError("缺少结算区间")
    if abs(math.fsum(row["net"] for row in rows) - summary["net"]) > 1.0e-6:
        raise ValueError("已结算归因总额不一致")
    for row in rows:
        terms = math.fsum(x for x in row["parts"].values() if x is not None)
        if abs(terms - row["net"]) > 1.0e-6:
            raise ValueError("区间损益分解不一致")


def detail(live, uid, account, match, revisions):
    candidate = read(live / "revisions" / (uid + ".json"))
    if candidate["summary"] != match or match["version"] != account["summary"]["model"]:
        raise ValueError("策略版本与迭代记录不同")
    if match["end"] > account["through"]:
        raise ValueError("历史评估结束时间晚于账户时点")
    for item in match["comparisons"]:
        if not math.isclose(item["base"] + item["increment"], item["result"], abs_tol=1.0e-7):
            raise ValueError("策略改动和对照差额不一致")
    history = []
    for row in account["rows"]:
        name = "|".join([uid, str(row["start"]), str(row["end"])])
        events = revisions[name]
        if (
            row["revision"] != len(events)
            or events[-1]["evidence"] != row["evidence"]
            or events[-1]["model"] != match["version"]
        ):
            raise ValueError("复盘解释版本不一致")
        if len(events) > 1:
            history.append(dict(start=row["start"], end=row["end"], events=events))
    decisions = read(live / "experience" / (uid + ".json"))
    if (
        decisions["through"] != account["through"]
        or decisions["uid"] != uid
        or len(decisions["cards"]) != len(account["rows"])
    ):
        raise ValueError("交易员复盘与账户时段数量不一致")
    for card, row in zip(decisions["cards"], account["rows"]):
        meta = card["meta"]
        if (
            meta["model"] != match["version"]
            or meta["decision_time"] != row["start"]
            or meta["first_end"] != row["end"]
        ):
            raise ValueError("经验卡的策略或时点不符")
        if abs(card["result"]["net"] - row["net"]) > 1.0e-6 or meta["end_time"] > account["through"]:
            raise ValueError("经验卡损益或后续观察区间无效")
    lag = read(live / "lag" / (uid + ".json"))
    checks = lag["checks"]
    if lag["through"] != account["through"] or uid != lag["account"] or len(checks) != len(account["rows"]):
        raise ValueError("执行时点与账户数量或范围不一致")
    for check, row in zip(checks, account["rows"]):
        if (
            check["start"] != row["start"]
            or check["end"] != row["end"]
            or not 0 <= check["matched"] <= check["trades"] <= row["trades"]
        ):
            raise ValueError("延迟对照时点或可比成交数不符")
    return dict(account=account, research=candidate, changes=history, cards=decisions["cards"], lag=checks)


def assemble(live, work):
    diag = read(live / "diagnosis/index.json")
    registry = read(live / "diagnosis/verdict-history.json")
    review = read(live / "revisions/index.json")
    if review["original"] != digest(live / "iterations/index.json"):
        raise ValueError("原始回放与当前记录的版本不一致")
    grade = read(live / "regimes/scores.json")
    experience = read(live / "experience/index.json")
    timing = read(live / "lag/summary.json")
    if timing["through"] != diag["through"]:
        raise ValueError("延迟复核进度与账户时点不同")
    if experience["through"] != diag["through"] or experience["total"] != diag["segments"]:
        raise ValueError("经验卡和已核对区间未对齐")
    estimate = read(live / "regimes/suitability.json")
    stamp = diag["through"]
    coverage = read(live / "marginal/index.json")
    if coverage["through"] != stamp:
        raise ValueError("减仓复核时点不同")
    advice = compile_actions(live, stamp)
    trial = read(live / "conditional/report.json")
    hold = read(live / "retention/index.json")
    if hold["through"] != min(stamp, hold["finish"]) or hold["definition"] != digest(
        live / "case-audits" / f"hold-{hold['start']}.json"
    ):
        raise ValueError("跨小时仓位对照的时点或规则改变")
    if len(hold["results"]) != hold["plans"] or any(
        abs(item["control"] + item["edge"] - item["alternate"]) > 1.0e-6 for item in hold["results"]
    ):
        raise ValueError("跨小时仓位对照的净值不符")
    definition = read(live / "conditional/definition.json")
    if trial["through"] != min(stamp, definition["end"]) or trial["start"] != definition["start"]:
        raise ValueError("临时交易实验时间与研究时间不一致")
    if trial["hours"] != len(trial["trace"]) or not trial["triggers"] and abs(trial["edge"]) > 1.0e-6:
        raise ValueError("临时交易的触发与两条路径收益不一致")
    if [arm["version"] for arm in trial["arms"]] != [definition["parent"], definition["version"]]:
        raise ValueError("未按登记版本进行临时交易实验")
    accounts = {}
    linked = {r["uid"]: r for r in review["accounts"]}
    if grade["through"] != stamp or len(linked) != len(diag["accounts"]):
        raise ValueError("策略归因、事前排序与迭代范围不同")
    for base in diag["accounts"]:
        uid = base["key"]
        if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9-]+", uid) or uid in accounts:
            raise ValueError("策略名称无效或重复")
        record = read(live / "diagnosis" / (uid + ".json"))
        check_ledger(record, base, stamp)
        accounts[uid] = record
    when = grade["latest"]["ticket"]["boundary"]
    prediction = live / "regimes" / f"{when}-issued.json"
    ticket, notice = check_forecast(live / "regimes", prediction, estimate, accounts)
    if grade["latest"] != dict(ticket=ticket, notice=notice):
        raise ValueError("事前策略排序版本错误")
    portfolio = []
    for uid, account in accounts.items():
        info = linked[uid]
        match = estimate["rows"][uid]
        scope = match["group"]
        state = notice["universes"][scope]
        earlier = match["terms"][state["slot"]]
        if digest(live / "revisions" / (uid + ".json")) != review["hashes"][uid]:
            raise ValueError("策略版本记录与校验值不符")
        full = detail(live, uid, account, info, registry)
        full["liquidity"] = {
            card["card_id"]: coverage["cards"][card["card_id"]]
            for card in full["cards"]
            if card["card_id"] in coverage["cards"]
        }
        full["states"] = match["terms"]
        atomic_json(work / (uid + ".json"), full)
        portfolio.append(
            dict(
                **account["summary"],
                fit=earlier,
                group=scope,
                rank=ticket["ranking"][scope].index(uid) + 1,
                changes=info["revisions"],
                reversals=info["reversals"],
                passed=info["passed"],
                comparison=[v["increment"] for v in info["comparisons"]],
            )
        )
    counts = Counter()
    for item in portfolio:
        counts.update(item["loss_by_driver"])
    if sum(counts.values()) != diag["losses"] or sum(v["intervals"] for v in portfolio) != diag["segments"]:
        raise ValueError("策略亏损明细汇总有误")
    for file, area in TABLES.items():
        shutil.copyfile(live / area / file, work / file)
    evidence = {f.name: digest(f) for f in sorted(work.iterdir())}
    report = dict(
        through=stamp,
        versions=evidence,
        model=review["signature"],
        accounts=portfolio,
        market=grade,
        terms=diag["components"],
        experience=experience,
        advice=advice,
        conditional=trial,
        retention=hold,
        timing=timing,
        inputs=review["parameters"],
        losses=diag["losses"],
        segments=diag["segments"],
        drivers=dict(counts),
        revisions=diag["changes"],
        actions={r.key: r.label for r in RULES},
    )
    raw = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False)
    identifier = hashlib.sha256(raw.encode()).hexdigest()
    atomic_json(work / "index.json", dict(identity=identifier, **report))
    return dict(identity=identifier, through=stamp, boundary=when, summary=digest(work / "index.json"))


def publish(live, output):
    output.mkdir(exist_ok=True, parents=True)
    current = output / "latest.json"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp) / "data"
        work.mkdir()
        manifest = assemble(live, work)
        target = output / manifest["identity"]
        if current.exists():
            old = read(current)
            if old["through"] > manifest["through"] or old["boundary"] > manifest["boundary"]:
                raise ValueError("较早报告不能覆盖最新报告")
        if target.is_dir():
            if any(digest(target / v.name) != digest(v) for v in work.iterdir()):
                raise ValueError("相同快照编号对应不同的研究结果")
        else:
            work.rename(target)
        atomic_json(current, manifest)
    print(manifest["identity"], manifest["through"], manifest["boundary"])
    return manifest


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--live", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    publish(args.live, args.output)


if __name__ == "__main__":
    main()
