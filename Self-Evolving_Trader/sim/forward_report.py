from __future__ import annotations
import argparse
from collections import Counter
import math
from pathlib import Path
from .group_ledger import verify, read, frozen
from .regime_observation import digest
from .basket import utc
from .attribution import midpoint
from .live_table import write
from microstructure.watch import atomic_json

LABELS = {
    "equal-long": "等权多头",
    "equal-short": "等权空头",
    "rate-short": "单向空头",
    "ridge-short": "岭回归空头",
    "growth-short": "岭回归空头 · 复投",
    "cycle-momentum": "趋势切换 · 动量",
    "rate": "多空组合 · 48 小时",
    "positions-6h": "持仓差异 · 6 小时",
    "positions-12h": "持仓差异 · 12 小时",
    "positions-24h": "持仓差异 · 24 小时",
    "relative-ratio-buffer": "持仓差异 · 优先保留原仓",
    "global-accounts": "全体账户逆向",
    "global-accounts-buffer": "全体账户逆向 · 优先保留原仓",
    "base-relative": "原相对收益组合",
    "blend-half": "选币变化减半",
    "blend-third": "选币变化保留三分之一",
    "paired-third": "选币和参照变化保留三分之一",
    "regime-half": "反弹时选币变化减半",
}
CANDIDATES = ("regime-half", "blend-half", "blend-third", "paired-third")
PRIMARY = CANDIDATES[0]
CONTROL = "base-relative"


def consistent(x, y):
    if not math.isclose(x, y, abs_tol=1.0e-6, rel_tol=1.0e-10):
        raise ValueError("前瞻模拟账本不一致")


def time_receipt(root, spec, when):
    folder = root / "events" / str(when)
    decision = read(folder / "decision.json")
    info = read(folder / "inputs.json")
    stamp = read(root / "locks" / f"{when}.json")
    attest = read(root / "witness" / f"{when}.json")
    if not (
        decision["boundary"] == attest["boundary"] == when
        and decision["trial"] == stamp["trial"] == digest(root / "trial.json")
        and (when - spec["lead"]) * 1000
        <= decision["issued_ms"]
        <= stamp["stamp"]
        <= attest["received"]
        < when * 1000
        and stamp["decision"] == attest["decision"] == digest(folder / "decision.json")
        and stamp["inputs"] == decision["inputs"] == digest(folder / "inputs.json")
        and info["inputs"][str(when)] == attest["market"]
        and info["market_cutoff"] == when - 3600
        and attest["lock"] == digest(root / "locks" / f"{when}.json")
    ):
        raise ValueError("交易计划、行情或确认时间不完整")
    return decision, info


def net_profile(row, account, stop, spec):
    label = row["group"]
    pnl = account["hours"]
    if len(pnl) != (stop - spec["start"]) // 3600 or any(v["invalid"] for v in pnl):
        raise ValueError("未能核对共同模拟小时")
    settled = [x for x in account["trades"] if x["ts"] < stop * 1000]
    contributions = {s: math.fsum(x["pnl"][s] for x in pnl) for s in spec["symbols"]}
    total = math.fsum(contributions.values())
    consistent(row["net"], total)
    if pnl:
        consistent(row["rate"], total / len(pnl))
    leader = max(contributions, key=contributions.get)
    worst = min(contributions, key=contributions.get)
    profile = dict(
        id=label,
        name=LABELS[label],
        hours=len(pnl),
        net=total,
        rate=row["rate"],
        drawdown=row["drawdown"],
        last=row["last"],
        fills=len(settled),
        pending=len(account["trades"]) - len(settled),
        debit=math.fsum(x["fee"] for x in settled),
        funding=math.fsum(math.fsum(q["amounts"].values()) for q in account["charges"] if q["time"] < stop),
        leader=leader if total or any(contributions.values()) else None,
        top=contributions[leader],
        worst=worst if contributions[worst] < 0 else None,
        bottom=min(0.0, contributions[worst]),
        positions=row["positions"],
    )
    return profile, contributions


def overlap(x, y):
    sides = set(x) | set(y)
    shared = math.fsum(
        min(abs(x[s]), abs(y[s])) for s in sorted(sides) if x.get(s, 0.0) * y.get(s, 0.0) > 0.0
    )
    full = math.fsum(max(abs(x.get(s, 0.0)), abs(y.get(s, 0.0))) for s in sorted(sides))
    return shared, full


def compare(root):
    status = verify(root)
    spec = read(root / "trial.json")
    stop = status["through"]
    accounts = {row["group"]: read(root / row["group"] / "paper.json") for row in status["rows"]}
    if set(accounts) != set(LABELS):
        raise ValueError("前瞻策略名单不完整")
    balances = {}
    bycoin = {}
    for row in status["rows"]:
        name = row["group"]
        balances[name], bycoin[name] = net_profile(row, accounts[name], stop, spec)
    parts = []
    changed = Counter()
    matches = Counter()
    denominator = Counter()
    orders = []
    credits = []
    for t in range(spec["start"], stop + 1, 3600):
        if t == spec["end"]:
            break
        plan, proof = time_receipt(root, spec, t)
        pre = read(root / "events" / str(t) / "before.json")
        index = (t - spec["start"]) // 3600
        positions = {}
        for uid, acct in accounts.items():
            holds = {}
            for trade in acct["trades"]:
                if trade["ts"] < (t + 3600) * 1000:
                    s = trade["symbol"]
                    holds[s] = holds.get(s, 0.0) + trade["quantity"] * midpoint(pre[s])
            positions[uid] = holds
            decision = plan["targets"][uid]
            if decision["due"]:
                base = plan["targets"][CONTROL]["weights"] if uid in CANDIDATES else None
                impact = (
                    math.fsum(abs(decision["weights"][s] - base[s]) for s in spec["symbols"]) if base else 0.0
                )
                if uid in CANDIDATES:
                    consistent(impact, proof["factors"][uid]["turnover"])
                orders.append(
                    [
                        utc(t),
                        uid,
                        plan["issued_ms"],
                        utc(t - 3600),
                        proof["breadth"],
                        proof["week_up"],
                        proof["trigger"],
                        impact,
                    ]
                )
            if t < stop:
                row = acct["hours"][index]
                if row["start"] != t:
                    raise ValueError("前瞻模拟时间偏移")
                net = math.fsum(row["pnl"].values())
                parts.append([utc(t), utc(t + 3600), uid, LABELS[uid], net])
        if t == stop:
            continue
        for uid in accounts:
            n, d = overlap(positions[uid], positions[CONTROL])
            matches[uid] += n
            denominator[uid] += d
            if d - n > 1.0e-6:
                changed[uid] += 1
    for uid, row in balances.items():
        row.update(
            against=balances[CONTROL]["net"],
            delta=row["net"] - balances[CONTROL]["net"],
            different=changed[uid],
            overlap=matches[uid] / denominator[uid] if denominator[uid] > 0 else None,
        )
        for s, net in bycoin[uid].items():
            credits.append([uid, row["name"], s, net, net - bycoin[CONTROL][s]])
    result = sorted(balances.values(), key=lambda t: (-t["net"], t["id"]))
    return (
        dict(
            through=stop,
            first=spec["start"],
            last=spec["end"],
            capital=spec["capital"],
            funding="USDT",
            finished=status["finished"],
            hours=status["hours"],
            trial=digest(root / "trial.json"),
            reference=CONTROL,
            primary=PRIMARY,
            rows=result,
        ),
        parts,
        orders,
        credits,
    )


def publish(source, root):
    header, parts, orders, credits = compare(source)
    output = root / "snapshots" / str(header["through"])
    output.mkdir(exist_ok=True, parents=True)
    files = {}
    table = []
    for v in header["rows"]:
        table.append(
            [
                v[key]
                for key in (
                    "id",
                    "name",
                    "hours",
                    "net",
                    "rate",
                    "last",
                    "drawdown",
                    "delta",
                    "positions",
                    "fills",
                    "debit",
                    "funding",
                    "leader",
                    "top",
                    "different",
                    "overlap",
                )
            ]
        )
    history = [
        (
            "ranking",
            "模型 策略 结算小时 净收益 每小时净收益 上一小时 最大回撤% 相对原配置净增量 当前持仓数 已结算区间成交数 成交手续费 资金费支出 主要合约 主要合约贡献 仓位有别小时 同向重合比例",
            table,
        ),
        ("instruments", "模型 策略 合约 净收益 相对原配置净增量", credits),
        ("periods", "开始UTC 截止UTC 模型 策略 净收益", parts),
        (
            "signals",
            "生效UTC 模型 留存时间毫秒 行情截至UTC 24小时上涨比例 BTC近七日上涨 触发反弹保护 目标与原配置的绝对权重差",
            orders,
        ),
    ]
    for name, labels, data in history:
        file = output / (name + ".csv")
        write(file, labels.split(), data)
        files[file.name] = digest(file)
    summary = output / "summary.json"
    frozen(summary, dict(header, files=files))
    atomic_json(root / "latest.json", dict(through=header["through"], sha256=digest(summary)))
    print(utc(header["through"]), header["hours"], len(table), digest(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.source, args.output)


if __name__ == "__main__":
    main()
