from __future__ import annotations
import json
from hashlib import sha256
from pathlib import Path
from sim.study_snapshot import require, number


def validate_leg(item, scale, events):
    name = item["symbol"]
    require(name in events and item["side"] in (-1, 1), "盘口与意向不匹配")
    _, event, snapshot = events[name]
    require(item["exchange"] == event and item["snapshot"] == snapshot, "意向和报价时间不符")
    qty = number(item["qty"])
    step = number(item["step"])
    tick = number(item["tick"])
    entry = number(item["entry"])
    limit = number(item["limit"])
    stop = number(item["stop"])
    price = number(item["reference"])
    side = item["side"]
    require(min(qty, step, tick, entry, limit, stop, price) > 0.0, "意向不是有效正值")
    require(
        abs(qty / step - round(qty / step)) < 1.0e-6
        and abs(limit / tick - round(limit / tick)) < 1.0e-6
        and abs(stop / tick - round(stop / tick)) < 1.0e-6,
        "意向精度不符",
    )
    require(
        (entry - limit) * side <= 1.0e-10
        and 0.0 < (entry - stop) * side <= 0.06 * entry + 1.0e-10
        and abs((stop - entry * (1.0 - 0.06 * side))) <= tick + 1.0e-10
        and abs(limit / price - 1.0) <= 0.0025001,
        "成交价、限价或保护价异常",
    )
    require(
        0.0 < number(item["spread_bps"]) <= 20 and number(item["visible"]) >= 5.0 * qty,
        "价差或盘口深度未达标",
    )
    require(
        abs(qty * entry - number(item["notional"])) < 1.0e-7
        and number(item["minimum"]) <= qty * entry <= 6.0 * scale + 1.0e-7,
        "名义金额不符",
    )
    loss = number(item["loss_at_stop"])
    require(
        qty * (abs(entry - stop) + entry * 0.00075 + stop * 0.00095) <= loss + 1.0e-7 and loss <= 0.8000001,
        "止损损失不符",
    )
    return loss


def validate_options(rows, events, existing, room):
    require([r["scale"] for r in rows] == [1, 2], "缺少仓位对照")
    for row in rows:
        orders = row["orders"]
        products = [v["symbol"] for v in orders]
        require(not row["blocked"] or not orders, "暂停时存在新增意向")
        require(
            len(existing) + len(orders) <= 2
            and len(set(products)) == len(orders)
            and not existing.intersection(products),
            "新增合约重复",
        )
        spent = sum(validate_leg(v, row["scale"], events) for v in orders)
        value = sum(number(v["notional"]) for v in orders)
        require(
            not orders or value <= number(row["nominal"]) + 1.0e-7 <= 12 * row["scale"] + 1.0e-6,
            "总名义超出限制",
        )
        require(
            0.0 <= number(row["remaining"]) and abs(spent + number(row["remaining"]) - room) < 1.0e-7,
            "剩余保护额度异常",
        )


def validate_record(record, at, previous):
    require(
        record["paper"] is True
        and record["action"] == at
        and record["until"] == at + 60
        and record["previous"] == previous,
        "意向与原账本不一致",
    )
    require(
        record["before"]
        < at * 1000
        <= record["minutes"]
        <= record["verified"]
        <= record["created"]
        < (at + 60) * 1000,
        "意向创建时序异常",
    )
    times = record["events"]
    require(len(times) <= 20 and not set(record["unavailable"]).intersection(times), "盘口列表异常")
    for opening, event, receive in times.values():
        require(
            record["minutes"] <= opening <= receive <= record["verified"]
            and at * 1000 <= event <= receive + 250,
            "盘口时间无效",
        )
        require(record["created"] - min(opening, event) <= 2500, "意向创建时的盘口过期")
    r = record["result"]
    current = r["current"]
    held = current["held"]
    existing = {v["name"] for v in held}
    require(len(existing) == len(held) <= 2 and 0.0 <= number(current["budget"]) <= 0.8000001, "持仓核验失败")
    for pos in held:
        require((number(pos["entry"]) - number(pos["stop"])) * number(pos["qty"]) > 0.0, "保护价方向异常")
    require(all(v["blocked"] == current["blocked"] for v in r["profiles"]), "持仓状态未同步")
    validate_options(r["profiles"], times, existing, number(current["budget"]))
    validate_options(r["fresh"], times, set(), 0.80)


def read_summary(path):
    raw = json.loads(path.read_bytes())
    page = raw["data"]
    require(
        isinstance(page, str) and sha256(page.encode()).hexdigest() == raw["checksum"], "公开意向摘要无效"
    )
    return json.loads(page)


def arrivals(base: Path, packet, now):
    start, end = packet["start"], packet["end"]
    require(start <= packet["through"] <= end, "账本时间超出观察区间")
    candidates = [
        int(f.stem)
        for f in (base.parent / "prompt-board").glob("*.json")
        if f.is_file() and not f.is_symlink() and f.stem.isascii() and f.stem.isdigit() and len(f.stem) == 10
    ]
    history = []
    latest = None
    for at in sorted(set(v for v in candidates if start <= v <= end and v % 3600 == 900 and v * 1000 <= now)):
        record = read_summary(base.parent / "prompt-board" / f"{at}.json")
        previous = read_summary(base / f"{at - 900}.json")
        require(
            previous["through"] == at - 900
            and previous["paper"] is True
            and previous["start"] == start
            and previous["end"] == end,
            "前期账本信息无效",
        )
        validate_record(record, at, previous["proof"])
        current = record["result"]["current"]
        book = previous["profiles"][0]
        positions = {v["name"]: v for v in book["positions"]}
        require(
            {v["name"] for v in current["held"]} == set(positions)
            and all(
                abs(number(leg[key]) - number(positions[leg["name"]][key])) <= 1.e-10
                for leg in current["held"]
                for key in ("entry", "qty", "stop")
            ),
            "前期持仓不一致",
        )
        require(not (book["issues"] or book["frozen"]) or current["blocked"], "前期风控状态未承接")
        require(record["created"] <= now, "意向来自未来")
        history.append(
            dict(
                at=at,
                lag=record["created"] - at * 1000,
                missing=len(record["unavailable"]),
                blocked=bool(record["result"]["current"]["blocked"]),
            )
        )
        latest = record
    if latest is None:
        return dict(records=[], current=None, validUntil=0)
    last_ms = min(
        [
            latest["until"] * 1000,
            *[min(opened, event) + 2500 for opened, event, _ in latest["events"].values()],
        ]
    )
    if (
        latest["unavailable"]
        or latest["result"]["current"]["blocked"]
        or not latest["events"]
        or packet["through"] != latest["action"] - 900
    ):
        last_ms = 0
    return dict(records=history, current=latest, validUntil=last_ms)
