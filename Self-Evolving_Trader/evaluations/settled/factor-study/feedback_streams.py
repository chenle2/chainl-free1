from __future__ import annotations
from collections import defaultdict
import json
import math
from sim.feedback import require, Window, classify, stable_sum
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.paper import executable
from feedback_accounts import ROOT


def small(cutoff, observed):
    streams = defaultdict(dict)
    executions = []
    records = []
    exposure = []
    for source, file in [("pilot-controlled", "account"), ("pilot-arrival", "ledger")]:
        folder = ROOT / source / file
        prev = {}
        for path in sorted(folder.glob("*.json")):
            t = int(path.stem)
            if t > cutoff:
                continue
            data = read(path)
            start = data["start"]
            require(
                data.get("through", data.get("time")) == t and data["paper"] and start <= t,
                "模拟账户时点缺失",
            )
            records.append([source, t, digest(path)])
            for a in data["accounts"]:
                label = (
                    str(a["name"])
                    if source == "pilot-controlled"
                    else str(a["delay"]) + "-" + str(a["scale"])
                )
                route = source, label
                last = a["curve"][-1]
                ready = not a["issues"] and last["at"] == t
                closed = stable_sum(r["realized"] - r["fee"] for r in a["actions"]) - stable_sum(
                    m["paid"] for m in a["payments"]
                )
                require(abs(a["cash"] - closed - a["original"]) < 1.0e-6, "小额策略余额未核对")
                if t == start:
                    continue
                prior = prev.get(label)
                if prior:
                    require(
                        prior[0] == t - 900
                        and prior[1] == a["actions"][: len(prior[1])]
                        and prior[2] == a["payments"][: len(prior[2])],
                        "小额账户追溯失败",
                    )
                    before = prior[3]
                    orders = a["actions"][len(prior[1]) :]
                    payments = a["payments"][len(prior[2]) :]
                    ready = ready and prior[4]
                else:
                    require(t == start + 900, "缺少第一次估值")
                    orders = a["actions"]
                    payments = a["payments"]
                    before = a["original"]
                prev[label] = (
                    t,
                    a["actions"],
                    a["payments"],
                    last["net"],
                    not a["issues"] and last["at"] == t,
                )
                fees = stable_sum(v["fee"] for v in orders)
                funding = stable_sum(v["paid"] for v in payments)
                amount = stable_sum(abs(v["qty"]) * v["price"] for v in orders)
                gain = last["net"] - before
                streams[route][t - 900] = Window(
                    t - 900,
                    t,
                    gain,
                    fees,
                    funding,
                    len(orders),
                    amount,
                    ready,
                    classify(gain, fees, funding, None, None, ready),
                    observed,
                )
                for v in orders:
                    executions.append(
                        [
                            *route,
                            t - 900,
                            v.get("received", int(v["at"] * 1000)),
                            v["symbol"],
                            v["qty"],
                            v["price"],
                            v["fee"],
                            v["realized"],
                            "已核对" if ready else "行情缺失",
                        ]
                    )
                exposure.append(
                    [
                        *route,
                        t,
                        last["net"],
                        last["reserve"],
                        last["exposure"],
                        len(a["positions"]),
                        len(a["misses"]),
                        len(a["issues"]),
                        int(a["frozen"]),
                    ]
                )
    return dict(streams), executions, exposure, records


def indicative(cutoff):
    observations = []
    book_files = {
        int(f.stem.split("-")[1]): f
        for f in (ROOT / "pilot-eighty").glob("*/books-*.json")
        if int(f.stem.split("-")[1]) <= cutoff
    }
    for t, f in sorted(book_files.items()):
        observed = read(f)
        later = book_files.get(t + 900)
        prices = (
            {}
            if not later
            else {(d["venue"], d["symbol"]): d["book"] for d in read(later)["rows"] if d["timely"]}
        )
        for key, v in observed["recommended"].items():
            for order in v["orders"]:
                name = order["symbol"]
                qty = int(order["side"]) * float(order["qty"])
                entry = float(order["entry"])
                book = prices.get((v["venue"], name))
                status = "未到期" if later is None else "无报价"
                gross = fees = net = None
                if book:
                    try:
                        px = executable(book, -qty, dict(commission=7.5, spread=4.0, slippage=2.0))
                        gross = (px - entry) * qty
                        fees = abs(qty) * (px + entry) * 0.00075
                        net = gross - fees
                        status = "仅报价对照"
                    except ValueError:
                        status = "缺少可退出深度"
                observations.append([t, key, v["venue"], name, qty, entry, net, gross, fees, status])
            if not v["orders"]:
                observations.append([t, key, v["venue"], "", 0, 0, None, None, None, "没有意向"])
    return observations


def timing(cutoff):
    rows = []
    for f in sorted((ROOT / "prompt-board").glob("*.json")):
        at = int(f.stem)
        if at > cutoff:
            continue
        original = read(f)
        import hashlib

        require(
            hashlib.sha256(original["data"].encode()).hexdigest() == original["checksum"], "快速意向摘要不符"
        )
        prompt = json.loads(original["data"])
        require(prompt["paper"] and prompt["action"] == at, "时点记录不匹配")
        fresh = prompt["result"]["fresh"][0]
        orders = {v["symbol"]: v for v in fresh["orders"]}
        removed = dict(fresh["skipped"])
        for goal in prompt["result"]["targets"]:
            name = goal["symbol"]
            for lag in (500, 3000, 15000, 45000):
                p = ROOT / "pilot-arrival" / str(at) / (str(lag) + ".json")
                if not p.is_file():
                    rows.append([at, name, lag, None, None, None, None, None, None, None, "待核对"])
                    continue
                work = read(p)
                require(work["reference"] == digest(f), "后续盘口未关联原始意向")
                tick = next((r for r in work["rows"] if r["symbol"] == name and r["timely"]), None)
                side = goal["side"]
                limit = float(goal["limit"])
                px = float(orders[name]["entry"]) if name in orders else None
                if tick:
                    book = tick["book"]
                    bid = float(book["bids"][0][0])
                    ask = float(book["asks"][0][0])
                    next_px = ask if side > 0 else bid
                    impact = (next_px / px - 1) * side * 10000 if px else None
                    spread = 20000 * (ask - bid) / (ask + bid)
                    delta = (next_px - limit) * side
                    status = "价格超出限价" if delta > 0 else "一档价在限价内"
                else:
                    next_px = impact = spread = None
                    status = "行情不满足时效"
                rows.append(
                    [
                        at,
                        name,
                        lag,
                        prompt["created"] - at * 1000,
                        work["received"] - work["target"] + lag,
                        px,
                        next_px,
                        impact,
                        spread,
                        removed.get(name, ""),
                        status,
                    ]
                )
    return rows


def conditional(cutoff, observed):
    import csv
    from datetime import datetime

    data = defaultdict(dict)
    for p in [ROOT / "conditional/hourly.csv", *sorted((ROOT / "research-review").glob("*/hourly.csv"))]:
        if not p.is_file():
            continue
        with p.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not {"开始 UTC", "结束 UTC", "原净收益", "仅主策略净收益"} <= row.keys():
                    continue
                t = int(datetime.fromisoformat(row["开始 UTC"].replace("Z", "+00:00")).timestamp())
                e = int(datetime.fromisoformat(row["结束 UTC"].replace("Z", "+00:00")).timestamp())
                if e > cutoff:
                    continue
                require(e == t + 3600, "反事实窗口不连续")
                for k in ("原净收益", "仅主策略净收益"):
                    n = float(row[k])
                    require(math.isfinite(n), "反事实缺少净额")
                    data[p.parent.name, k][t] = Window(
                        t, e, n, 0.0, 0.0, 0, 0.0, True, "既有反事实对照", observed
                    )
    return dict(data)
