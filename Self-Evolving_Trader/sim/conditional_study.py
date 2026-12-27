from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
import math
from pathlib import Path
import time

from microstructure.watch import atomic_json
from . import paper
from .basket import readonly, utc
from .book_receipt import validate
from .group_ledger import frozen, read
from .live_table import write
from .regime_observation import digest
from .trader_view import checksum


HOUR = 3600
ARM = ("原策略", "仅主策略")


def register(original, directory, start, end):
    path = directory / "definition.json"
    if path.is_file():
        existing = read(path)
        if existing["start"] != start or existing["end"] != end:
            raise ValueError("已登记的实验期限不同")
        return existing
    now = time.time_ns() // 1000000
    if not (start - HOUR) * 1000 < now < start * 1000 or start >= end or start % HOUR or end % HOUR:
        raise ValueError("实验需在第一笔可能的成交前登记")
    root = original / "hour-v7"
    ledger = read(root / "paper.json")
    model = read(root / "model.json")
    if (
        digest(root / "model.json") != ledger["model"]
        or model["sizing"]["turn"] != 24
        or "continuation" not in model
    ):
        raise ValueError("持仓对照与原模型不一致")
    if (
        ledger.get("active")
        or ledger.get("limits")
        or ledger["next"] != start
        or ledger["deferred"]
        or ledger["invalid"]
    ):
        raise ValueError("不能在触发、挂单或结算未完成时接续持仓")
    if ledger["mark"]["time"] != start - HOUR:
        raise ValueError("缺少登记前一小时收盘净值")
    candidate = deepcopy(model)
    candidate.pop("continuation")
    trial = dict(
        start=start,
        end=end,
        issued_ms=now,
        arms=list(ARM),
        parent=ledger["model"],
        baseline=model,
        version=checksum(candidate),
        initial=ledger["positions"],
        capital=ledger.get("capital", ledger["scenario"]["notional"] * len(ledger["positions"])),
        references=ledger["references"],
        index=ledger["next"],
        program=digest(Path(__file__)),
        settings=dict(earliest=0, latest=120, eligible=False),
    )
    frozen(path, trial)
    return trial


def definition(folder):
    identity = read(folder / "definition.json")
    if digest(Path(__file__)) != identity["program"] or identity["issued_ms"] >= identity["start"] * 1000:
        raise ValueError("对照实现发生变化或登记时间无效")
    stripped = deepcopy(identity["baseline"])
    stripped.pop("continuation")
    if checksum(stripped) != identity["version"]:
        raise ValueError("新方案发生变化")
    return identity


def lock(original, folder, t):
    spec = definition(folder)
    if not spec["start"] <= t < spec["end"]:
        raise ValueError("计划超过实验区间")
    path = folder / "plans" / f"{t}.json"
    if path.exists():
        return read(path)
    observed = read(original / "hour-v7/paper.json")
    plan = observed.get("pending")
    at = time.time_ns() // 1000000
    if (
        observed["model"] != spec["parent"]
        or not plan
        or plan["boundary"] != t
        or plan["input_end"] != t - HOUR
    ):
        raise ValueError("逐时策略尚未提交决策")
    if not plan["input_end"] <= plan["issued"] <= at / 1000 < t or not plan["conditional"]:
        raise ValueError("决策顺序异常")
    if spec["start"] == t and observed["positions"] != spec["initial"]:
        raise ValueError("登记后原持仓已经变化")
    receipt = dict(issued_ms=at, boundary=t, signal=plan, definition=digest(folder / "definition.json"))
    frozen(path, receipt)
    return receipt


def tick_prices(original, names, start, end):
    frames = {}
    with closing(readonly(original / "quotes.sqlite3")) as db:
        for row in db.execute(
            "SELECT ts,symbol,price,bid,ask,bid_qty,ask_qty,book_ms FROM quotes "
            "WHERE ts>=? AND ts<? ORDER BY ts,symbol",
            (start * 1000, end * 1000),
        ):
            when, name, *values = row
            if name in names:
                frames.setdefault(when, {})[name] = values
    return [dict(asof_ms=t, quotes=rows) for t, rows in frames.items()]


def collect(original, live, directory, at):
    spec = definition(directory)
    if not spec["start"] <= at <= spec["end"] or time.time() < at + 185:
        raise ValueError("收集时点未满足成交和资金费的确认期")
    path = directory / "tapes" / f"{at}.json"
    if path.exists():
        return read(path)
    names = spec["baseline"]["spec"]["symbols"]
    before = paper.closing_books(original, at)
    quotes = paper.last_quotes(original, at)
    if set(names) - set(before) or set(names) - set(quotes):
        raise ValueError("缺少起始或结束估值行情")
    earlier = tick_prices(original, names, at - HOUR + 300, at) if at > spec["start"] else []
    entry = None
    funding = []
    if at < spec["end"]:
        entry = read(live / "post-depth" / f"{at}.json")
        if entry["boundary"] != at or set(entry["entries"]) != set(names):
            raise ValueError("两个方案需要使用完整的同一批成交盘口")
        funding = [list(row) for row in paper.funding_rates(original, at, at + 60) if row[0] in names]
    record = dict(
        boundary=at,
        books={s: before[s] for s in names},
        last={s: list(quotes[s]) for s in names},
        minute=earlier,
        entry=entry,
        funding=funding,
    )
    frozen(path, record)
    return record


def begin(spec, arm):
    model = spec["baseline"]
    state = paper.new_account(model, spec["parent"] if arm == 0 else spec["version"], spec["start"])
    if state["capital"] != spec["capital"]:
        raise ValueError("逐时原账户与实验本金不一致")
    state["positions"] = deepcopy(spec["initial"])
    state["references"] = dict(spec["references"])
    state["active"] = False
    state["limits"] = {}
    return state


def mark(state, event):
    moment = event["boundary"]
    if state["next"] != moment:
        raise ValueError("估值顺序错误")
    last = (moment - HOUR + 300) * 1000 - 1
    active = bool(state["limits"])
    for frame in event["minute"]:
        if not last < frame["asof_ms"] < moment * 1000:
            raise ValueError("止盈路径时点不连续")
        last = frame["asof_ms"]
        if state["limits"]:
            paper.check_limits(state, frame)
    if active and not event["minute"]:
        raise ValueError("缺少被动成交所需行情")
    paper.record_hour(state, moment, event["last"], books=event["books"])
    if any(v is None for v in state["mark"]["nav"].values()) or (
        state["hours"] and state["hours"][-1]["invalid"]
    ):
        raise ValueError("估值不完整")
    return math.fsum(state["mark"]["nav"].values())


def execute(state, plan, event, conditional):
    when = event["boundary"]
    signal = deepcopy(plan["signal"])
    if signal["boundary"] != when or not signal["issued"] * 1000 <= plan["issued_ms"] < when * 1000:
        raise ValueError("信号未按时封存")
    if not conditional:
        signal["conditional"] = None
        signal["take_profit"] = None
    paper.apply_condition(state, signal, event["last"])
    state["forecasts"].append(signal)
    if set(signal["due"]) - {r[0] for r in event["funding"]}:
        raise ValueError("缺少资金费率")
    debits = paper.charge(state, event["funding"])
    state["charges"].append(dict(time=when, amounts=debits))
    sizing = signal["allocation"] if not state["active"] else None
    config = state["scenario"]
    rules = {}
    for name, position in state["positions"].items():
        entry = event["entry"]["entries"][name]
        stamp = entry["time"]
        validate(entry, when, name, stamp)
        if entry["book"]["E"] < when * 1000 or not when * 1000 <= stamp < (when + 120) * 1000:
            raise ValueError("调仓行情与整点错位")
        rules[name] = entry["rules"]
        args = (entry["book"], rules[name], config["notional"], config["costs"], stamp)
        if sizing:
            if not sizing["due"] and not sizing["restore"]:
                continue
            trade = paper.managed_fill(position, name, sizing, *args)
        else:
            trim = bool(
                signal.get("trim")
                and abs(position["qty"]) * event["last"][name][0] > 1.2 * config["notional"]
            )
            trade = paper.apply_fill(position, name, signal["side"][name], *args, trim=trim)
        if trade:
            state["trades"].append(trade)
    paper.arm_limits(state, signal, dict(rules=rules), event["last"])
    state["next"] = when + HOUR
    return state["active"]


def validate_experiment(directory, through):
    spec = definition(directory)
    if through % HOUR or not spec["start"] <= through <= spec["end"]:
        raise ValueError("复算边界无效")
    states = [begin(spec, k) for k in range(2)]
    initial = None
    paths = []
    triggers = []
    for tick in range(spec["start"], through + 1, HOUR):
        data = read(directory / "tapes" / f"{tick}.json")
        if data["boundary"] != tick:
            raise ValueError("市场时间与文件名不符")
        values = [mark(state, data) for state in states]
        if initial is None:
            if abs(values[0] - values[1]) > 1.0e-8:
                raise ValueError("起始持仓无可比性")
            initial = values[0]
        else:
            increments = [math.fsum(state["hours"][-1]["pnl"].values()) for state in states]
            paths.append(
                [
                    utc(tick - HOUR),
                    utc(tick),
                    *increments,
                    increments[1] - increments[0],
                    values[0] - initial,
                    values[1] - initial,
                    values[1] - values[0],
                ]
            )
        if tick == spec["end"]:
            break
        locked = read(directory / "plans" / f"{tick}.json")
        if locked["definition"] != digest(directory / "definition.json"):
            raise ValueError("评估阶段变更了规则")
        active = [execute(state, locked, data, k == 0) for k, state in enumerate(states)]
        if active[1]:
            raise ValueError("仅主策略不允许切换")
        if active[0]:
            triggers.append(tick)
        if not triggers and states[0]["positions"] != states[1]["positions"]:
            raise ValueError("未触发临时策略时仓位不同")
    outcomes = []
    for j, account in enumerate(states):
        history = account["hours"]
        income = math.fsum(math.fsum(row["pnl"].values()) for row in history)
        if abs(income - (values[j] - initial)) > 1.0e-6:
            raise ValueError("累计损益与估值差异不一致")
        trades = [item for item in account["trades"] if item["ts"] < through * 1000]
        outcomes.append(
            dict(
                label=ARM[j],
                net=income,
                rate=income / len(history) if history else None,
                orders=len(trades),
                fee=math.fsum(t["fee"] for t in trades),
                version=account["model"],
            )
        )
    return dict(
        start=spec["start"],
        through=through,
        stop=spec["end"],
        hours=len(paths),
        triggers=triggers,
        arms=outcomes,
        edge=outcomes[1]["net"] - outcomes[0]["net"],
        trace=paths,
        complete=through == spec["end"],
    )


def publish(directory, through):
    report = validate_experiment(directory, through)
    write(
        directory / "hourly.csv",
        [
            "开始 UTC",
            "结束 UTC",
            "原净收益",
            "仅主策略净收益",
            "单期差异",
            "原累计",
            "仅主策略累计",
            "累计差异",
        ],
        report["trace"],
    )
    atomic_json(directory / "report.json", report)
    print(
        utc(through),
        report["hours"],
        len(report["triggers"]),
        [round(t["net"], 4) for t in report["arms"]],
        report["edge"],
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("register", "freeze", "settle", "verify"))
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--live", type=Path, required=True)
    cli.add_argument("--time", type=int, required=True)
    cli.add_argument("--end", type=int)
    a = cli.parse_args()
    folder = a.live / "conditional"
    if a.mode == "register":
        if not a.end:
            cli.error("必须指定研究终止时间")
        register(a.original, folder, a.time, a.end)
        print(digest(folder / "definition.json"))
    elif a.mode == "freeze":
        event = lock(a.original, folder, a.time)
        print(utc(a.time), a.time - event["issued_ms"] / 1000, digest(folder / "plans" / f"{a.time}.json"))
    elif a.mode == "settle":
        collect(a.original, a.live, folder, a.time)
        publish(folder, a.time)
    else:
        publish(folder, a.time)


if __name__ == "__main__":
    main()
