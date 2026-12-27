from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from microstructure.watch import atomic_json
from . import book_receipt, paper
from .basket import timestamp, utc
from .live_table import write
from .rate_live import set_budget
from .reconcile import recompute


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen(path, data):
    if path.is_file():
        if read(path) != data:
            raise ValueError(f"{path.name} 与已保存的观测不一致")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, data)


def cohorts(source, names, start, end):
    if not names or len(names) != len(set(names)) or start >= end or start % 3600 or end % 3600:
        raise ValueError("账户或时间范围无效")
    models = {}
    revisions = {}
    for name in names:
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError("账户名称无效")
        raw = (source / name / "model.json").read_bytes()
        model = json.loads(raw)
        rule = model["spec"]
        if rule["kind"] != "rate" or rule["seconds"] != 3600 or model["lag_hours"] != 1:
            raise ValueError("仅支持使用相同滞后的小时组合")
        if max(timestamp(model[k]) for k in ("fit_end", "ranking_end")) > start - 3600:
            raise ValueError("拟合或排名时间超过首笔交易信息截止时间")
        if timestamp(model["asof"]) > start:
            raise ValueError("合约名单尚未生效")
        if model["scenario"]["notional"] != model["capital"] or model["capital"] <= 0:
            raise ValueError("初始本金与成交模型不一致")
        revisions[name] = hashlib.sha256(raw).hexdigest()
        models[name] = model
    first = models[names[0]]
    symbols = first["spec"]["symbols"]
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("合约名单为空或包含重复项")
    for model in models.values():
        if (
            model["spec"]["symbols"] != symbols
            or model["scenario"] != first["scenario"]
            or model["asof"] != first["asof"]
        ):
            raise ValueError("同一轮模拟必须使用相同币种、成本和本金")
    return models, dict(
        start=start,
        end=end,
        symbols=symbols,
        asof=first["asof"],
        capital=first["capital"],
        versions=revisions,
    )


def initialize(output, source, manifest):
    output.mkdir(parents=True, exist_ok=True)
    frozen(output / "trial.json", manifest)
    for name, digest in manifest["versions"].items():
        folder = output / name
        folder.mkdir(exist_ok=True)
        path = folder / "model.json"
        payload = (source / name / "model.json").read_bytes()
        if digest != hashlib.sha256(payload).hexdigest():
            raise ValueError(f"{name} 配置被修改")
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"{name} 模型版本发生变化")
            continue
        if (folder / "paper.json").exists():
            raise ValueError("已有账本缺少模型")
        part = path.with_suffix(".tmp")
        part.write_bytes(payload)
        part.replace(path)


def validate_events(manifest, signal, event, payment):
    at = event["boundary"]
    if at % 3600 or not manifest["start"] <= at <= manifest["end"]:
        raise ValueError("结算时间不属于本轮模拟")
    names = set(manifest["symbols"])
    if set(event["quotes"]) != names or set(event["before"]) != names:
        raise ValueError("估值行情缺少合约")
    for book in event["before"].values():
        if not 0 < at * 1000 - book["received"] <= 30000:
            raise ValueError("估值盘口超出时间范围")
    if at == manifest["end"]:
        if event["entries"] or payment or signal:
            raise ValueError("到期后仍有调仓或资金费")
        return
    if signal["boundary"] != at or payment["boundary"] != at or signal["input_end"] != at - 3600:
        raise ValueError("信号、盘口或资金费的时间不一致")
    if not signal["input_end"] * 1000 <= signal["issued_ms"] < at * 1000:
        raise ValueError("决策时间无效")
    if set(signal["targets"]) != set(manifest["versions"]) or set(event["entries"]) != names:
        raise ValueError("缺少模拟账户或调仓报价")
    for symbol, snapshot in event["entries"].items():
        stamp = snapshot["time"]
        book_receipt.validate(snapshot, at, symbol, stamp)
        if not manifest["delay"] * 1000 <= stamp - at * 1000 < manifest["timeout"] * 1000:
            raise ValueError("模拟成交时点越界")
        if snapshot["book"]["E"] < at * 1000:
            raise ValueError("使用了整点前的调仓盘口")
    charged = set()
    for sym, ms, rate, mark in payment["rows"]:
        if sym not in names or sym in charged or not at * 1000 <= ms < (at + 60) * 1000 or mark <= 0:
            raise ValueError("资金费时点、合约、标记价格或记录数量无效")
        charged.add(sym)
    if set(signal["due"]) - charged:
        raise ValueError("待收取资金费的合约未全部结算")


def advance(state, folder, name, signal, event, payment, terminal):
    at = event["boundary"]
    if state["next"] != at or state["invalid"]:
        raise ValueError("账本没有连续结算")
    paper.record_hour(state, at, event["quotes"], books=event["before"])
    if any(x is None for x in state["mark"]["nav"].values()) or (
        state["hours"] and state["hours"][-1]["invalid"]
    ):
        raise ValueError("期末平仓估值不完整")
    if terminal:
        state["finished"] = True
        return
    allocation = deepcopy(signal["targets"][name])
    decision = dict(
        boundary=at,
        issued=signal["issued_ms"] // 1000,
        input_end=signal["input_end"],
        due=signal["due"],
        allocation=allocation,
    )
    set_budget(state, decision, event["quotes"])
    if state["invalid"]:
        raise ValueError("可用资金无效")
    state["forecasts"].append(decision)
    state.setdefault("books_since", state["first"])
    amounts = paper.charge(state, payment["rows"])
    state["charges"].append(dict(time=at, amounts=amounts))
    if allocation["due"]:
        for symbol, pos in state["positions"].items():
            if not pos["qty"] and not allocation["weights"][symbol]:
                continue
            entry = event["entries"][symbol]
            trade = paper.managed_fill(
                pos,
                symbol,
                allocation,
                entry["book"],
                entry["rules"],
                state["scenario"]["notional"],
                state["scenario"]["costs"],
                entry["time"],
            )
            if trade:
                trade["book_sha256"] = book_receipt.save(
                    folder, at, symbol, entry["time"], entry["book"], entry["rules"]
                )
                state["trades"].append(trade)
    state["next"] += 3600


def commit(output, manifest, models, signal, event, payment):
    validate_events(manifest, signal, event, payment)
    at = event["boundary"]
    terminal = at == manifest["end"]
    folder = output / "events" / str(at)
    frozen(folder / "before.json", event["before"])
    frozen(folder / "market.json", event)
    if not terminal:
        frozen(folder / "decision.json", signal)
        frozen(folder / "funding.json", payment)
    frozen(output / "depth" / f"{at}.json", event["before"])
    for name, digest in manifest["versions"].items():
        path = output / name / "paper.json"
        state = read(path) if path.exists() else paper.new_account(models[name], digest, manifest["start"])
        if state["model"] != digest or state["first"] != manifest["start"]:
            raise ValueError("模拟账户版本或开始时间不一致")
        if state.get("finished") or state["next"] > at:
            continue
        advance(state, path.parent, name, signal, event, payment, terminal)
        atomic_json(path, state)
    return report(output, manifest, at)


def report(output, manifest, boundary):
    rows = []
    sequences = {}
    hours = (boundary - manifest["start"]) // 3600
    for name, digest in manifest["versions"].items():
        result = recompute(output, name)
        if (
            result["model"] != digest
            or result["valid"] != hours
            or result["completed"] != hours
            or result["fills"] != result["checked_books"]
            or result["invalid"]
        ):
            raise ValueError(f"{name} 账本、交易记录或有效小时数异常")
        state = read(output / name / "paper.json")
        if state["mark"]["time"] != boundary:
            raise ValueError("持仓估值时间不一致")
        pnl = result["hourly_net"]
        sequences[name] = pnl
        high = balance = manifest["capital"]
        worst = 0.0
        for gain in pnl:
            balance += gain
            high = max(high, balance)
            worst = max(worst, 1 - balance / high)
        rows.append(
            dict(
                group=name,
                model=digest,
                net=result["net_valid"],
                rate=result["usdt_per_hour"],
                drawdown=100 * worst,
                last=result["last_net"],
                fills=result["fills"],
                positions=result["positions"],
            )
        )
    rows.sort(key=lambda r: (r["rate"] is not None, r["rate"] or 0), reverse=True)
    table = [
        [
            r["group"],
            utc(manifest["start"]),
            utc(boundary),
            hours,
            manifest["capital"],
            r["net"],
            r["rate"],
            r["drawdown"],
            r["last"],
            r["positions"],
            r["fills"],
            r["model"][:10],
        ]
        for r in rows
    ]
    write(
        output / "summary.csv",
        [
            "模拟账户",
            "起始 UTC",
            "截至 UTC（不含）",
            "共同小时数",
            "初始本金 USDT",
            "结算净收益 USDT",
            "每小时净收益 USDT",
            "最大回撤 %",
            "上小时净收益 USDT",
            "当前持仓数",
            "当前累计成交笔数",
            "模型版本",
        ],
        table,
    )
    names = list(sequences)
    detail = [
        [
            utc(manifest["start"] + i * 3600),
            utc(manifest["start"] + (i + 1) * 3600),
            *[sequences[n][i] for n in names],
        ]
        for i in range(hours)
    ]
    write(output / "hourly.csv", ["起始 UTC", "结束 UTC", *names], detail)
    result = dict(
        first=manifest["start"],
        through=boundary,
        hours=hours,
        capital=manifest["capital"],
        rows=rows,
        finished=boundary == manifest["end"],
    )
    atomic_json(output / "status.json", result)
    return result


def compare_data(actual, expected, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path} 记录字段不一致")
        for key, val in expected.items():
            compare_data(actual[key], val, path + "." + key)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path} 记录数量不一致")
        for idx, (x, y) in enumerate(zip(actual, expected)):
            compare_data(x, y, path + f"[{idx}]")
        return
    if isinstance(expected, float):
        if not isinstance(actual, (float, int)):
            raise ValueError(f"{path} 数值类型错误")
        from .reconcile import check

        check(actual, expected, path)
        return
    if actual != expected:
        raise ValueError(f"{path} 值不一致")


def verify(root):
    manifest = read(root / "trial.json")
    names = list(manifest["versions"])
    models, identity = cohorts(root, names, manifest["start"], manifest["end"])
    if any(manifest[key] != value for key, value in identity.items()):
        raise ValueError("模型文件与冻结版本不一致")
    status = read(root / "status.json")
    through = status["through"]
    if not manifest["start"] <= through <= manifest["end"] or through % 3600:
        raise ValueError("核对时间超出实验范围")
    with TemporaryDirectory() as temp:
        rebuilt = Path(temp)
        initialize(rebuilt, root, manifest)
        states = {
            k: paper.new_account(models[k], v, manifest["start"]) for k, v in manifest["versions"].items()
        }
        for t in range(manifest["start"], through + 1, 3600):
            folder = root / "events" / str(t)
            last = t == manifest["end"]
            signal = None if last else read(folder / "decision.json")
            charges = None if last else read(folder / "funding.json")
            event = read(folder / "market.json")
            if (
                t != event["boundary"]
                or read(folder / "before.json") != event["before"]
                or read(root / "depth" / f"{t}.json") != event["before"]
            ):
                raise ValueError("保存的估值盘口或结算时间不一致")
            validate_events(manifest, signal, event, charges)
            frozen(rebuilt / "depth" / f"{t}.json", event["before"])
            for k, state in states.items():
                advance(state, rebuilt / k, k, signal, event, charges, last)
        for k, state in states.items():
            compare_data(read(root / k / "paper.json"), state, k)
            atomic_json(rebuilt / k / "paper.json", state)
            recompute(root, k)
        fresh = report(rebuilt, manifest, through)
        compare_data(status, fresh, "status")
    return status


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    args = cli.parse_args()
    status = verify(args.state)
    print(
        utc(status["through"]), status["hours"], len(status["rows"]), sum(r["fills"] for r in status["rows"])
    )


if __name__ == "__main__":
    main()
