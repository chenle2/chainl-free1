from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .paper import closing_books, executable

HOUR = 3600


def interval_receipt(folder: Path, state, gap):
    middle = gap["end"]
    path = folder.parent / "depth" / "observed" / f"{middle}.json"
    if not path.is_file():
        raise ValueError(f"{folder.name} 存在缺失或无效小时")
    info = json.loads(path.read_text(encoding="utf8"))
    proof = info["groups"].get(folder.name)
    if not proof or info["boundary"] != middle or info["unavailable"] != "depth":
        raise ValueError("未登记的盘口缺失")
    if not middle * 1000 < info["issued_ms"] < (middle + HOUR) * 1000:
        raise ValueError("缺失记录必须在下一次整点之前保存")
    digest = hashlib.sha256(json.dumps(gap, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if proof["model"] != state["model"] or digest != proof["digest"] or not proof["missing"]:
        raise ValueError("缺失记录、账户与模型摘要不匹配")
    if set(proof["missing"]) & set(closing_books(folder.parent, middle)):
        raise ValueError("声明缺失的盘口已存在")
    return proof


def marked_cash(root, state, boundary):
    names = state["positions"]
    cash = {s: 0.0 for s in names}
    units = {s: 0.0 for s in names}
    seen = set()
    for event in state["charges"]:
        if event["time"] >= boundary:
            continue
        if event["time"] in seen:
            raise ValueError("重复的资金费结算")
        seen.add(event["time"])
        for symbol, amount in event["amounts"].items():
            cash[symbol] -= amount
    commission = state["scenario"]["costs"]
    for order in state["trades"]:
        if order["ts"] >= boundary * 1000:
            continue
        symbol = order["symbol"]
        units[symbol] += order["quantity"]
        cash[symbol] -= order["quantity"] * order["price"] + order["fee"]
    books = closing_books(root, boundary)
    for symbol, size in units.items():
        if abs(size) < 1.0e-10:
            continue
        if symbol not in books:
            raise ValueError("合计区间端点仍缺少有效盘口")
        trade = executable(books[symbol], -size, commission)
        cash[symbol] += size * trade - abs(size * trade) * commission["commission"] / 10000.0
    if not all(math.isfinite(x) for x in cash.values()):
        raise ValueError("区间估值无效")
    return cash, units


def combine(folder, state, earlier, later):
    begin, middle, end = earlier["start"], earlier["end"], later["end"]
    if not earlier["invalid"] or not later["invalid"] or middle != later["start"] or end - begin != 2 * HOUR:
        raise ValueError("仅允许合计相邻的两个缺失小时")
    proof = interval_receipt(folder, state, earlier)
    first, units = marked_cash(folder.parent, state, begin)
    last, _ = marked_cash(folder.parent, state, end)
    for row in state["trades"]:
        if begin * 1000 <= row["ts"] < middle * 1000:
            units[row["symbol"]] += row["quantity"]
    missing = set(units) - set(closing_books(folder.parent, middle))
    held = {s for s in missing if abs(units[s]) > 1.0e-10}
    if held != set(proof["missing"]):
        raise ValueError("实际未覆盖的持仓与缺失清单不同")
    mark = state.get("mark")
    if mark and mark["time"] == end:
        for k, amount in last.items():
            value = mark["nav"][k]
            if value is None or not math.isclose(amount, value, abs_tol=1.0e-6):
                raise ValueError("端点净值与账户留存记录不一致")
    realized = dict.fromkeys(first, 0.0)
    for trade in state["trades"]:
        if begin * 1000 <= trade["ts"] < end * 1000:
            realized[trade["symbol"]] += trade["realized"]
    for event in state["charges"]:
        if begin <= event["time"] < end:
            for symbol, amount in event["amounts"].items():
                realized[symbol] -= amount
    return dict(
        start=begin, end=end, pnl={k: last[k] - first[k] for k in first}, realized=realized, combined=True
    )


def intervals(folder, state, first, end):
    rows = [h for h in state["hours"] if first <= h["start"] < end]
    if first >= end or first % HOUR or end % HOUR:
        raise ValueError("需要完整的自然小时区间")
    if [h["start"] for h in rows] != list(range(first, end, HOUR)) or any(
        h["end"] - h["start"] != HOUR for h in rows
    ):
        raise ValueError(f"{folder.name} 存在缺失或无效小时")
    result = []
    i = 0
    while i < len(rows):
        item = rows[i]
        if not item["invalid"]:
            result.append(item)
            i += 1
            continue
        if i + 1 >= len(rows):
            raise ValueError(f"{folder.name} 存在缺失或无效小时")
        result.append(combine(folder, state, item, rows[i + 1]))
        i += 2
    return result


def combined_periods(folder, state):
    rows = state["hours"]
    if not any(item["invalid"] for item in rows):
        return []
    certificates = folder.parent / "depth" / "observed"
    if not certificates.is_dir():
        return []
    results = []
    for index, item in enumerate(rows[:-1]):
        if not item["invalid"] or not rows[index + 1]["invalid"]:
            continue
        if not (certificates / (str(item["end"]) + ".json")).is_file():
            continue
        interval = combine(folder, state, item, rows[index + 1])
        results.append(
            dict(
                start=interval["start"],
                end=interval["end"],
                index=index,
                net=math.fsum(interval["pnl"].values()),
                by_symbol=interval["pnl"],
            )
        )
    return results


def daily_records(state, periods):
    records = {d["end"]: d for d in state["days"]}
    for stop in {(p["start"] // 86400 + 1) * 86400 for p in periods}:
        start = stop - 86400
        if stop in records or start < state["first"]:
            continue
        window = [r for r in state["hours"] if start <= r["start"] < stop]
        blocks = [r for r in periods if start <= r["start"] and r["end"] <= stop]
        invalid = {r["start"] for r in window if r["invalid"]}
        covered = {t for r in blocks for t in (r["start"], r["start"] + HOUR)}
        if invalid != covered or [r["start"] for r in window] != list(range(start, stop, HOUR)):
            continue
        values = {}
        for symbol in state["positions"]:
            amount = math.fsum(r["pnl"][symbol] for r in window if not r["invalid"])
            values[symbol] = amount + math.fsum(r["by_symbol"][symbol] for r in blocks)
        records[stop] = dict(
            end=stop,
            by_symbol=values,
            pnl=math.fsum(values.values()),
            positive=sum(v > 1.0e-9 for v in values.values()),
            combined=len(blocks),
        )
    return [records[key] for key in sorted(records)]


def totals(values, bridges, offset, length, principal):
    if not 0 <= offset < offset + length <= len(values) or principal <= 0:
        raise ValueError("统计区间与可用样本不一致")
    end = offset + length
    blocks = {item["index"]: item["net"] for item in bridges}
    if len(blocks) != len(bridges):
        raise ValueError("合计区间重复")
    i = offset
    equity = peak = principal
    loss = 0.0
    while i < end:
        value = values[i]
        if value is None:
            if i not in blocks or i + 1 >= end or values[i + 1] is not None:
                raise ValueError("统计区间在未观测时点被截断")
            value = blocks[i]
            i += 1
        if not math.isfinite(value):
            raise ValueError("统计区间存在无效数字")
        equity += value
        peak = max(peak, equity)
        loss = max(loss, 1.0 - equity / peak)
        i += 1
    net = equity - principal
    return round(net, 6), round(net / length, 6), round(loss * 100, 4)
