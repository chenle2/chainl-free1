from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .forward_report import LABELS, consistent
from .group_ledger import frozen, read, verify
from .live_table import write
from .regime_observation import digest
from .trader_view import ACTIONS, checksum

EFFECTS = {
    "direction": "市场方向",
    "selection": "选币",
    "size": "持仓分配",
    "spread": "价差与滑点",
    "fee": "手续费",
    "funding": "资金费",
    "reserve": "退出成本变化",
}
KEYS = set(EFFECTS) | {"timing", "implementation"}
PERIOD = ("account", "name", "start", "end", "pnl", *EFFECTS, "action", "reason", "grade", "worst", "loss")
RECORD = (
    "account",
    "name",
    "start",
    "issued",
    "market",
    "choice",
    "argument",
    "opposition",
    "invalidate",
    "comparisons",
    "revision",
    "status",
    "lesson",
)


def fields(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_files(folder, archives):
    for name, expected in archives.items():
        if Path(name).name != name or not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError("复盘附件缺失或摘要不一致")


def lessons(folder, descriptor):
    name = descriptor["collection"]
    if not name.startswith("collections/") or len(Path(name).parts) != 2 or Path(name).name in (".", ".."):
        raise ValueError("经验记录位置无效")
    store = folder / name
    check_files(store, descriptor["files"])
    entries = {}
    for file in sorted(descriptor["files"]):
        for line in (store / file).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            meta = item["meta"]
            key = (meta["account"].removeprefix("forward."), meta["decision_time"])
            if key in entries or item["card_id"] != f"forward.{key[0]}-{key[1]}":
                raise ValueError("经验记录标识无效或重复")
            entries[key] = item
    if len(entries) != descriptor["count"]:
        raise ValueError("经验记录数不一致")
    return entries


def plans(source, desk, spec, stamp):
    result = {}
    for t in range(spec["start"], stamp["boundary"], 3600):
        file = desk / f"plans/{t}.json"
        entry = read(file)
        seal = read(desk / f"received/{t}.json")
        original = source / f"events/{t}/decision.json"
        if (
            entry["source"] != digest(original)
            or seal["source"] != entry["source"]
            or digest(file) != seal["sha256"]
        ):
            raise ValueError("事前判断与信号摘要不一致")
        if (
            entry["boundary"] != t
            or not read(original)["issued_ms"] <= entry["issued_ms"] <= seal["stamp"] < t * 1000
        ):
            raise ValueError("事前判断时间无效")
        if stamp["sources"][str(t)] != checksum(entry):
            raise ValueError("复盘使用的判断与事前记录不同")
        for name, model in spec["versions"].items():
            plan = entry["plans"]["forward." + name]
            scene = plan["scene"]
            if (scene["uid"], scene["stamp"], scene["cutoff"], scene["model"]) != (
                "forward." + name,
                t,
                t - 3600,
                model,
            ):
                raise ValueError("事前判断与策略时段不一致")
            result[name, t] = (entry["issued_ms"], plan)
    return result


def terms(file):
    parts = {}
    for item in fields(file):
        key = (item["账户"], timestamp(item["时点UTC"]))
        name = item["分项"]
        mapping = parts.setdefault(key, {})
        if name not in KEYS or name in mapping:
            raise ValueError("重复或未知损益分项")
        value = float(item["损益"]) if item["损益"] else None
        if name in EFFECTS:
            if value is None or not math.isfinite(value):
                raise ValueError("缺少有效损益分项")
        elif value is not None:
            raise ValueError("共享调仓盘口已单独计入价差与滑点")
        mapping[name] = value
    return parts


def options(card, at, stop):
    choices = card["counterfactual"]
    outcomes = {}
    for field, horizon in (("options", 1), ("six_hours", 6)):
        evidence = choices.get(field)
        if not evidence:
            continue
        if at + horizon * 3600 > stop:
            raise ValueError("动作比较使用未完成的时段")
        baseline = evidence["scheduled"]["net"]
        if horizon == 1:
            consistent(baseline, card["result"]["net"])
        values = []
        for code, c in sorted(evidence.items()):
            if code not in ACTIONS:
                raise ValueError("未知动作")
            consistent(c["net"] - baseline, c["delta"])
            values.append(
                dict(
                    code=code,
                    action=ACTIONS[code],
                    net=c["net"],
                    change=c["delta"],
                    draw=c["drawdown"],
                    orders=c["orders"],
                )
            )
        outcomes[str(horizon)] = values
    return outcomes


def interval(record, prior, card, at, stop, breakdown, ledger):
    issued, plan = prior
    meta = card["meta"]
    uid = record["账户"]
    if meta["plan"] != checksum(plan) or meta["model"] != ledger["model"] or meta["issued_ms"] != issued:
        raise ValueError("复盘与预先留存的判断不一致")
    if not at + 3600 <= meta["end_time"] <= stop or meta["available_ms"] < meta["end_time"] * 1000:
        raise ValueError("复盘时点不符")
    first = ledger["hours"][(at - ledger["first"]) // 3600]
    if first["start"] != at or first["invalid"]:
        raise ValueError("复盘时段缺少实际结算")
    total = math.fsum(first["pnl"].values())
    if set(breakdown) != KEYS:
        raise ValueError("损益归因分项不全")
    consistent(total, math.fsum(breakdown[k] for k in EFFECTS))
    consistent(total, float(record["净收益"]))
    consistent(total, card["result"]["net"])
    for k in EFFECTS:
        consistent(breakdown[k], card["result"]["accounting"][k])
    if plan["rule"] != record["事前建议"] or plan["choice"] != card["decision"]["choice"]:
        raise ValueError("复盘中更改了事前选择")
    output = options(card, at, stop)
    return dict(
        account=uid,
        name=LABELS[uid],
        start=at,
        end=at + 3600,
        pnl=total,
        **{k: breakdown[k] for k in EFFECTS},
        action=record["账户动作"],
        reason=record["原因假设"],
        grade=record["方向验证"],
        worst=record["最差合约"],
        loss=float(record["最差合约损益"]),
        issued=issued,
        market=plan["scene"]["regime"],
        choice=plan["rule"],
        argument=card["reason"],
        opposition=card["objection"],
        invalidate=card["invalidate"],
        revision=record["修订"],
        status=card["status"],
        lesson=card["lesson"],
        comparisons=output,
        versions=len(card["versions"]),
        references=int(record["引用经验数"]),
        focus=plan["scene"]["vulnerable"],
    )


def report(source, desk, cards):
    status = verify(source)
    start = status["first"]
    t = status["through"]
    if not start < t:
        raise ValueError("等待第一个完整小时")
    spec = read(source / "trial.json")
    root = desk / "results" / str(t)
    index = read(root / "index.json")
    if (
        index["through"] != t
        or index["book"] != digest(source / "status.json")
        or index["cards"]["through"] != t
    ):
        raise ValueError("复盘、经验记录与已结算时段不一致")
    check_files(root, index["files"])
    authored = read(root / "issuance.json")
    if authored["boundary"] != t or authored["at"] < t * 1000:
        raise ValueError("复核时间不一致")
    forecast = plans(source, desk, spec, authored)
    archive = lessons(cards, index["cards"])
    parts = terms(root / "contributions.csv")
    if not forecast.keys() == archive.keys() == parts.keys() or len(archive) != index["cases"]:
        raise ValueError("计划和复盘的覆盖范围不一致")
    accounts = {name: read(source / name / "paper.json") for name in spec["versions"]}
    records = {}
    for data in fields(root / "decisions.csv"):
        at = timestamp(data["时点UTC"])
        key = data["账户"], at
        if key in records or key not in forecast:
            raise ValueError("逐时结论与事前计划未对齐")
        records[key] = interval(data, forecast[key], archive[key], at, t, parts[key], accounts[key[0]])
    if records.keys() != forecast.keys():
        raise ValueError("有计划未复核")
    for row in status["rows"]:
        key = row["group"]
        consistent(math.fsum(records[key, when]["pnl"] for when in range(start, t, 3600)), row["net"])
    return dict(
        through=t,
        first=start,
        trial=digest(source / "trial.json"),
        hours=status["hours"],
        source=digest(root / "index.json"),
        rows=[records[k] for k in sorted(records)],
    )


def publish(source, desk, cards, target):
    view = report(source, desk, cards)
    folder = target / "snapshots" / str(view["through"])
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, keys, title in (
        (
            "effects.csv",
            PERIOD,
            [
                "编号",
                "策略",
                "开始UTC",
                "截至UTC",
                "净收益",
                *EFFECTS.values(),
                "账户动作",
                "原因假设",
                "方向复核",
                "最大亏损合约",
                "合约损益",
            ],
        ),
        (
            "reviews.csv",
            RECORD,
            "编号 策略 开始UTC 留存时间毫秒 市场状态 事前建议 决策理由 反向证据 失效条件 备选动作 修订 复核结论 经验".split(),
        ),
    ):
        rows = []
        for row in view["rows"]:
            values = [row[key] for key in keys]
            values[2] = utc(row["start"])
            if name == "effects.csv":
                values[3] = utc(row["end"])
            else:
                values[9] = json.dumps(row["comparisons"], ensure_ascii=False, sort_keys=True)
            if len(title) != len(values):
                raise ValueError("导出字段与内容不匹配")
            rows.append(values)
        file = folder / name
        write(file, title, rows)
        files[name] = digest(file)
    fresh = folder / "summary.json"
    frozen(fresh, dict(view, files=files))
    atomic_json(target / "latest.json", dict(through=view["through"], sha256=digest(fresh)))
    return len(view["rows"]), digest(fresh)


def main():
    args = argparse.ArgumentParser()
    for k in ("source", "desk", "cards", "target"):
        args.add_argument("--" + k, type=Path, required=True)
    cmd = args.parse_args()
    print(*publish(cmd.source, cmd.desk, cmd.cards, cmd.target))


if __name__ == "__main__":
    main()
