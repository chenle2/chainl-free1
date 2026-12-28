from __future__ import annotations
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
import math

from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.study_snapshot import require, number, table


def close(first, second):
    require(
        math.isclose(number(first), number(second), abs_tol=1.0e-7, rel_tol=1.0e-10),
        "复算与模拟账本金额不一致",
    )


def selected(root, study, name):
    directory = root / study
    proof = read(directory / "proof.json")
    require(digest(directory.with_suffix(".json")) == proof["plan"], "研究方案摘要不符")
    return table(directory, name + ".csv", proof["files"])


def filter_rows(rows, fields):
    return [row for row in rows if all(row[k] == str(v) for k, v in fields.items())]


def historical(root):
    cases = selected(root, "margin-stress-115", "profiles")
    single = filter_rows(cases, {"进场分钟": 15, "高费用": 0, "退出等待": 1, "递补": 0, "日损倍数": 1})
    funds = []
    for raw in single:
        leverage = number(raw["逐仓倍数"])
        size = number(raw["名义倍数"])
        period = [
            v
            for v in cases
            if number(v["日损倍数"]) == 1
            and number(v["逐仓倍数"]) == leverage
            and number(v["名义倍数"]) == size
        ]
        require(len(period) == 24, "杠杆压力缺少对照")
        close(number(raw["净收益"]) / 34896.0, raw["每小时"])
        funds.append(
            dict(
                size=size,
                leverage=leverage,
                nominal=round(12 * size, 2),
                rate=number(raw["每小时"]),
                net=number(raw["净收益"]),
                draw=number(raw["回撤"]),
                worst=number(raw["最差日"]),
                maxLoss=number(raw["最大日损"]),
                buffer=number(raw["最低剩余比例"]),
                missing=int(float(raw["缺失标记"])),
                unsafe=sum(number(v["压力050"]) > 0 for v in period),
                tests=len(period),
                minNet=min(number(r["净收益"]) for r in period),
                maxDraw=max(number(r["回撤"]) for r in period),
                maxExposure=number(raw["最高持仓"]),
            )
        )
    require(len({(r["size"], r["leverage"]) for r in funds}) == len(funds) == 54, "名义金额或保证金档位缺失")
    settings = {"方式": 2, "进场分钟": 15, "高费用": 0, "退出等待": 1, "递补": 0}
    rows = selected(root, "sparse-pilot-111", "annual")
    paths = filter_rows(rows, settings)
    yearly = []
    for r in paths:
        yearly.append(
            dict(
                year=int(r["年"]),
                gain=number(r["期末"]) - number(r["期初"]),
                start=number(r["期初"]),
                end=number(r["期末"]),
                trades=int(float(r["开仓数"])),
                fee=number(r["手续费"]),
                carry=-number(r["资金费"]),
                missing=int(float(r["缺价分钟"])),
            )
        )
    yearly.sort(key=lambda item: item["year"])
    require([v["year"] for v in yearly] == list(range(2022, 2027)), "年度账目残缺")
    baseline = next(r for r in funds if r["size"] == r["leverage"] == 1)
    close(sum(r["gain"] for r in yearly[1:]), baseline["net"])
    monthly = filter_rows(selected(root, "sparse-pilot-111", "monthly"), settings)
    primary = [
        dict(year=int(r["年"]), month=int(r["月"]), net=number(r["净收益"]))
        for r in monthly
        if int(r["年"]) > 2022
    ]
    require(len(primary) == 48, "月份缺失")
    close(math.fsum(r["net"] for r in primary), baseline["net"])
    near = filter_rows(
        selected(root, "account-recent-112", "profiles"),
        {"方式": 2, "进场分钟": 15, "高费用": 0, "偏移": 0, "热启动": 0},
    )
    recent = [
        dict(
            hours=int(r["小时"]),
            net=number(r["净收益"]),
            entered=int(float(r["建仓"])),
            draw=number(r["回撤"]),
        )
        for r in near
    ]
    require({v["hours"] for v in recent} == {69, 74}, "近期时段归档不全")
    return dict(sizes=funds, years=yearly, months=primary, recent=recent)


def validate_ledger(wallet, through, begin):
    close(wallet["original"], 80)
    position = defaultdict(float)
    cost = 0.0
    profit = 0.0
    holder = {}
    for action in wallet["actions"]:
        name = action["symbol"]
        require(begin <= action["at"] <= through, "动作时间异常")
        qty = number(action["qty"])
        price = number(action["price"])
        require(qty and price > 0.0, "成交量或价格不符")
        expected = abs(qty) * price * 0.00075
        close(action["fee"], expected)
        if action["action"] == "开仓":
            require(abs(position[name]) < 1.0e-8 and abs(qty) * price <= 6.0000001, "出现叠加或超额开仓")
            holder[name] = price
            close(action["realized"], 0.0)
        else:
            require(
                position[name] * qty < 0.0 and abs(qty) <= abs(position[name]) + 1.0e-7, "平仓方向或数量异常"
            )
            close(action["realized"], -qty * (price - holder[name]))
        position[name] += qty
        profit += number(action["realized"])
        cost += expected
    funding = math.fsum(number(v["paid"]) for v in wallet["payments"])
    close(wallet["cash"], 80.0 + profit - cost - funding)
    require(
        set(k for k, v in position.items() if abs(v) > 1.0e-7) == set(wallet["positions"]),
        "仓位和成交净额不一致",
    )
    require(len(wallet["positions"]) <= 2, "持仓数量超限")
    for name, entry in wallet["positions"].items():
        close(entry["qty"], position[name])
        close(entry["entry"], holder[name])
        require((entry["entry"] - entry["stop"]) * entry["qty"] > 0.0, "保护价方向错误")
    curve = wallet["curve"]
    require(curve and curve[-1]["at"] == through and curve[0]["at"] == begin, "估值缺口")
    require(all(a["at"] <= b["at"] for a, b in zip(curve, curve[1:])), "估值时间倒序")
    equity = number(curve[-1]["net"])
    close(curve[-1]["cash"], wallet["cash"])
    return dict(
        id=wallet["name"],
        cash=wallet["cash"],
        realized=profit,
        commission=cost,
        funding=-funding,
        net=equity - 80.0,
        nav=equity,
        reserve=curve[-1]["reserve"],
        frozen=wallet["frozen"],
        positions=list(wallet["positions"].values()),
        orders=wallet["actions"],
        issues=wallet["issues"],
        skips=wallet["misses"],
        series=[[v["at"], v["net"]] for v in curve],
    )


def current(live, root, through):
    study = root / "pilot-controlled-114.json"
    contract = read(study)["design"]
    begin = contract["建仓"]
    source = live / "pilot-controlled"
    record = source / "account" / f"{through}.json"
    ledger = read(record)
    require(
        begin <= through <= contract["截止"] and ledger["through"] == through and ledger["paper"] is True,
        "账户时段或类型错误",
    )
    require([r["time"] for r in ledger["records"]] == list(range(begin, through + 1, 900)), "快照时序不完整")
    issued = []
    for row in ledger["records"]:
        at = row["time"]
        hour = (at - 1) // 3600 * 3600
        folder = source / str(hour)
        prices = live / "pilot-eighty" / str(hour) / f"books-{at}.json"
        raw = source / "minutes" / str(at)
        require(
            digest(prices) == row["market"]
            and digest(raw / "receipt.json") == row["minutes"]
            and read(raw / "receipt.json")["bars"] == digest(raw / "archive.npz"),
            "盘口或分钟资料有变化",
        )
        if row["signal"] is None:
            continue
        work = folder / "tickets.json"
        require(digest(work) == row["signal"], "模拟计划摘要不一致")
        proposed = read(work)
        witness = read(folder / "receipt.json")
        registered = read(folder / "intent.json")
        require(
            digest(folder / "receipt.json") == proposed["precommitted"]
            and digest(folder / "intent.json") == witness["input"],
            "预先决策未核对",
        )
        require(
            registered["issued"] <= witness["received"] < at * 1000
            and registered["action"] == at
            and registered["plan"] == digest(study) == proposed["plan"],
            "时间顺序或研究方案不符",
        )
        require(
            registered["paper"]
            and proposed["paper"]
            and proposed["at"] == at
            and proposed["market"] == row["market"]
            and proposed["minutes"] == row["minutes"],
            "市场或账本不匹配",
        )
        choice = proposed["variants"][0]
        issued.append(
            dict(
                at=at,
                received=witness["received"],
                until=registered["until"],
                orders=choice["orders"],
                wanted=choice["wanted"],
                excluded=choice["excluded"],
            )
        )
    require(issued and len(ledger["accounts"]) == 4, "缺少执行记录")
    accounts = [validate_ledger(row, through, begin) for row in ledger["accounts"]]
    require([v["id"] for v in accounts] == [0, 1, 2, 3], "核验账户缺失")
    return dict(
        paper=True,
        through=through,
        start=begin,
        end=contract["截止"],
        plans=issued,
        profiles=accounts,
        proof=digest(record),
    )


def publish(base, when):
    root = base / "settled/factor-study/iteration/minute-fills/pressure-gain"
    require(when % 900 == 0 and when <= int(time.time()), "截止时间无效")
    packet = current(base / "live", root, when)
    packet["history"] = historical(root)
    encoded = json.dumps(packet, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    path = base / "live" / "pilot-board" / f"{when}.json"
    frozen(path, dict(data=encoded, checksum=sha256(encoded.encode()).hexdigest()))
    print(when, digest(path), packet["profiles"][0]["nav"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("through", type=int)
    args = parser.parse_args()
    publish(args.base, args.through)


if __name__ == "__main__":
    main()
