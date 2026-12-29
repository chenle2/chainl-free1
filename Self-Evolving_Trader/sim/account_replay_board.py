from __future__ import annotations

from .group_ledger import read
from .regime_observation import digest
from .study_snapshot import number, require, table


def registered(home, label, asof):
    path = home / (label + ".json")
    if not path.exists():
        return None
    plan = read(path)
    if plan["issued_ms"] > asof:
        return None
    return plan


def read_table(folder, name):
    receipt = read(folder / "proof.json")
    require(receipt["plan"] == digest(folder.with_suffix(".json")), "研究输入摘要不匹配")
    return table(folder, name, receipt["files"])


def outcome(rows):
    run = 0
    best = 0
    for value in rows:
        run = run + 1 if value >= 10 else 0
        best = max(best, run)
    return {"net": sum(rows), "count": sum(x >= 10 for x in rows), "streak": best}


def cash_comparison(home, asof):
    ref = registered(home, "settled-fraction-182", asof)
    if not ref:
        return None
    effects = home / "cash-exit-reserve-180"
    ledger = home / "exit-attribution-181"
    for folder in (effects, ledger):
        require(digest(folder / "proof.json") == source_hash(ref, folder / "proof.json"), "月度对照来源变化")
    source = read_table(effects, "effects.csv")
    cases = read_table(ledger, "case.csv")
    day_pairs = read_table(ledger, "effects.csv")
    scenarios = []

    def matches(r, env):
        return int(r["环境"]) == env and int(r["配置"]) == 2 and not int(r["名单"])

    for e in (0, 1):
        pairs = [r for r in day_pairs if matches(r, e)]
        reports = []
        for threshold in (10.1, 10.5, 15.0):
            active = [
                v
                for v in source
                if matches(v, e)
                and not int(v["剔除"])
                and number(v["清仓阈值"]) == threshold
                and number(v["维护率"]) == 0.05
            ]
            require(active and len({v["月份"] for v in active}) == len(active), "清仓对照缺失或重复")
            sample = sorted(
                (v for v in cases if matches(v, e) and number(v["阈值"]) == threshold),
                key=lambda v: int(v["日期"]),
            )
            begin = int(sample[0]["日期"])
            require(
                len(sample) == 30
                and all(
                    int(v["日期"]) == begin + i * 86400 and not int(v["整段状态"])
                    for i, v in enumerate(sample)
                ),
                "逐日剔除案例缺失",
            )
            net = sum(number(v["新净额"]) for v in active)
            if threshold in (10.1, 10.5):
                field = "原净额" if threshold == 10.1 else "新净额"
                require(abs(net - sum(number(v[field]) for v in pairs)) < 1e-5, "逐日传导与整月净额不同")
            reports.append(
                {
                    "trigger": threshold,
                    "net": net,
                    "months": len(active),
                    "reached": sum(int(number(v["新达标"])) for v in active),
                    "missed": sum(int(number(v["新触发后不足"])) for v in active),
                    "worst": min(number(v["新最差日"]) for v in active),
                    "example": outcome([number(v["原净额"]) for v in sample]),
                    "excluded": outcome([number(v["整段剔除"]) for v in sample]),
                    "start": begin,
                }
            )
        direct = sum(number(v["直接"]) for v in pairs)
        propagated = sum(number(v["传导"]) for v in pairs)
        require(
            abs(direct + propagated - reports[1]["net"] + reports[0]["net"]) < 1e-5, "复投与净额变化无法核平"
        )
        scenarios.append(
            {"env": e, "days": len(pairs), "rows": reports, "direct": direct, "carried": propagated}
        )
    return {"paper": True, "profiles": scenarios, "evidence": digest(ledger / "proof.json")}


def depth_history(rows, methods, fraction, expected):
    grouped = {}
    for r in rows:
        if (int(r["杠杆"]), number(r["上限"]), number(r["维护率"]), number(r["参与比例"])) != (
            2,
            1.8,
            0.05,
            fraction,
        ):
            continue
        i = int(r["方案"])
        if i not in methods:
            continue
        stamp = int(r["时点"])
        observed = grouped.setdefault(i, {})
        require(stamp not in observed, "一个方法下观察时间重复")
        observed[stamp] = r
    dates = set(grouped[methods[0]])
    require(len(dates) == expected and all(set(grouped[k]) == dates for k in methods), "深度筛选条件起点不同")
    common = sorted(t for t in dates if all(not grouped[i][t]["问题"] for i in methods))
    results = []
    for m in methods:
        valid = [grouped[m][t] for t in common]
        values = [number(v["净额"]) for v in valid]
        for v in valid:
            elapsed = (int(v["完结"]) / 1000 - int(v["时点"]) - 900) / 3600
            require(abs(number(v["净额"]) - number(v["每小时"]) * elapsed) < 1e-7, "退出耗时偏差")
            require(
                abs(number(v["毛额"]) - number(v["手续费"]) - number(v["资金费"]) - number(v["净额"])) < 1e-7,
                "成交明细未核平",
            )
        results.append(
            {
                "mode": m,
                "trades": sum(int(v["开仓"]) for v in valid),
                "net": sum(values),
                "fee": sum(number(v["手续费"]) for v in valid),
                "nominal": sum(number(v["名义额"]) for v in valid),
                "delayed": sum(number(v["延迟秒"]) > 0 for v in valid),
                "worst": min(values) if values else None,
            }
        )
    return {"share": fraction, "total": len(dates), "complete": len(common), "rows": results}


def saved(path, asof, time_field):
    if not path.exists():
        return None
    value = read(path)
    return value if value[time_field] <= asof else None


def signed_net(item):
    if not item["valid"]:
        return None
    net = number(item["net"])
    require(
        abs(net - number(item["gross"]) + number(item["fee"]) + number(item["funding"])) < 1e-7,
        "单次观察金额不符",
    )
    return net


def primary_results(folder, live, stamp, asof, design, proof):
    file = folder / "results.json"
    data = saved(file, asof, "known")
    if data is None:
        return []
    require(
        data["plan"] == proof
        and data["paper"]
        and data["start"] == stamp
        and data["decision"] == digest(folder / "decision.json")
        and data["reference"] == digest(live / "review.json")
        and all(digest(folder / f) == v for f, v in data["files"].items()),
        "分批退出复盘来源变化",
    )
    rows = []
    for item in data["rows"]:
        if item["rule"] != "原版" or item["leverage"] != 2 or item["mm"] != 0.05:
            continue
        result = item["result"]
        rows.append(
            {
                "mode": item["mode"],
                "share": item["share"],
                "trades": item["trades"],
                "nominal": number(item["gross"]),
                "margin": number(item["margin"]),
                "net": signed_net(result),
                "issue": result.get("error"),
                "delay": result.get("delay"),
            }
        )
    require(
        {(r["mode"], r["share"]) for r in rows} == {(m, q) for m in design["方案"] for q in design["比例"]}
        and len(rows) == len(design["方案"]) * len(design["比例"]),
        "预定深度结果不完整",
    )
    return rows


def forward_point(root, t, asof, design, main_key, depth_key):
    folder = root / "live/forward-depth-186" / str(t)
    live = root / "live/forward-margin-183" / str(t)
    start = t + 900
    point = {
        "start": start,
        "end": start + 3600,
        "status": "待准备",
        "selected": None,
        "filled": None,
        "net": None,
        "valid": None,
        "ordersAt": None,
        "entryAt": None,
        "rows": [],
    }
    history = saved(live / "history.json", asof, "issued")
    if not history:
        if asof >= t * 1000:
            point["status"] = "缺少预备记录"
        return point
    require(
        history["issued"] < t * 1000
        and history["t"] == t
        and history["paper"]
        and history["plan"] == main_key
        and history["data"]["cutoff"] == t - 3600
        and all(digest(live / f) == v for f, v in history["files"].items()),
        "公开行情输入不一致",
    )
    point["status"] = "准备完成"
    decision = saved(live / "intent.json", asof, "issued")
    if not decision:
        if asof >= (t + 840) * 1000:
            point["status"] = "缺少信号"
        return point
    require(
        (t + 720) * 1000 <= decision["issued"] < (t + 840) * 1000
        and decision["plan"] == main_key
        and decision["history"] == digest(live / "history.json")
        and decision["minutes"] == digest(live / "minutes.npz"),
        "信号时点错误",
    )
    point["status"] = "已登记信号"
    orders = saved(live / "orders.json", asof, "published")
    if not orders:
        if asof >= start * 1000:
            point["status"] = "缺少事前定价"
        return point
    require(
        (t + 840) * 1000 <= orders["published"] < start * 1000
        and orders["intent"] == digest(live / "intent.json")
        and orders["plan"] == main_key
        and orders["at"] == start
        and orders["paper"],
        "入场条件迟到",
    )
    point.update(
        status="已定价", selected=[v["symbol"] for v in orders["selected"]], ordersAt=orders["published"]
    )
    depth = saved(folder / "decision.json", asof, "time")
    if depth:
        require(
            orders["published"] <= depth["time"] < start * 1000
            and depth["orders"] == digest(live / "orders.json")
            and depth["plan"] == depth_key
            and all(v[1] < (t + 840) * 1000 for v in depth["quotes"]),
            "深度选择存在未来信息",
        )
        point["status"] = "已登记数量"
    quote = saved(live / "books-0.json", asof, "saved")
    if not quote or not (live / "opening.json").exists():
        if asof > (start + 90) * 1000:
            point["status"] = "等待开仓复核"
        return point
    opened = read(live / "opening.json")
    require(
        opened["books"] == digest(live / "books-0.json")
        and opened["orders"] == digest(live / "orders.json")
        and opened["plan"] == main_key
        and opened["paper"],
        "开仓依据变化",
    )
    if not opened["valid"]:
        point["status"] = "缺失开仓报价"
        return point
    require(start * 1000 <= quote["received"] < (start + 90) * 1000, "开仓窗口错误")
    entry = next(
        r["account"]
        for r in opened["scaled"]
        if r["rule"] == "原版"
        and r["account"]["maintenance"] == 0.05
        and r["account"]["factor"] == 1.8
        and r["account"]["leverage"] == 2
    )
    point.update(
        status="等待到期", entryAt=quote["received"], filled=len(entry["trades"]), notional=entry["gross"]
    )
    final = saved(live / "review.json", asof, "known")
    if not final:
        if asof > (point["end"] + 90) * 1000:
            point["status"] = "等待结算复核"
        return point
    require(
        final["paper"]
        and final["plan"] == main_key
        and final["start"] == start
        and final["accountCredit"] == 0
        and all(digest(live / f) == v for f, v in final["files"].items()),
        "一小时验收失败",
    )
    if not final["valid"]:
        point["status"] = "结算资料缺失"
        return point
    value = next(
        v["result"]
        for v in final["scaled"]
        if v["rule"] == "原版" and v["factor"] == 1.8 and v["leverage"] == 2 and v["maintenance"] == 0.05
    )
    point.update(
        valid=value["valid"], net=signed_net(value), status="已结清" if value["valid"] else value["error"]
    )
    if depth:
        point["rows"] = primary_results(folder, live, start, asof, design, depth_key)
        if point["rows"] and value["valid"]:
            ref = next(r for r in point["rows"] if r["mode"] == 1 and r["share"] == 1)
            require(
                ref["net"] is not None and abs(ref["net"] - point["net"]) < 1e-7,
                "首档足够时分批与直接平仓不一致",
            )
    return point


def forward_panel(root, home, asof):
    name = "forward-depth-186"
    later = registered(home, name, asof)
    if not later:
        return None
    design = later["design"]
    original = registered(home, "forward-margin-183", asof)
    require(original and original["design"]["时点"] == design["时点"] and not design["实盘"], "观察批次变化")
    main_key = digest(home / "forward-margin-183.json")
    depth_key = digest(home / (name + ".json"))
    files = home / "partial-depth-exit-185"
    hist = read_table(files, "events.csv")
    require(digest(files / "proof.json") == source_hash(later, files / "proof.json"), "历史深度对照发生变化")
    rows = [depth_history(hist, design["方案"], v, 78) for v in design["比例"]]
    observations = [forward_point(root, t, asof, design, main_key, depth_key) for t in design["时点"]]
    return {
        "paper": True,
        "proof": depth_key,
        "history": rows,
        "forecast": observations,
        "main": design["主项"],
    }


def source_hash(plan, file):
    hits = [v for k, v in plan["inputs"].items() if str(file) == k or str(file).endswith("/" + k)]
    require(len(hits) == 1, "证据文件未登记")
    return hits[0]


def validate_replays(data):
    if archive := data.get("depth"):
        require(
            archive["paper"]
            and len({o["start"] for o in archive["forecast"]}) == len(archive["forecast"]) == 6,
            "前向时点重复或缺失",
        )
        for row in archive["forecast"]:
            require(
                row["end"] - row["start"] == 3600 and (row["net"] is None or row["valid"] is True),
                "公开观察区间或状态有误",
            )
            require(row["ordersAt"] is None or row["ordersAt"] < row["start"] * 1000, "入场条件未及时固定")
            for candidate in row["rows"]:
                require(
                    abs(candidate["margin"] * 2 - candidate["nominal"]) < 1e-6
                    and candidate["nominal"] <= 144 + 1e-7,
                    "单次保证金异常",
                )
                require((candidate["net"] is None) == bool(candidate["issue"]), "未完成平仓计入净收益")
        for group in archive["history"]:
            require(0 <= group["complete"] <= group["total"] == 78, "历史观察数量变化")
    if comparison := data.get("cashExit"):
        require(comparison["paper"] and [v["env"] for v in comparison["profiles"]] == [0, 1], "执行条件缺失")
        for env in comparison["profiles"]:
            for variant in env["rows"]:
                require(
                    0 <= variant["example"]["streak"] <= variant["example"]["count"] <= 30, "样例达标天数有误"
                )
