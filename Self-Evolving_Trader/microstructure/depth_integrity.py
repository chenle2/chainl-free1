from __future__ import annotations

import math


def inspect_depth(sides):
    bids = sides["bids"]
    asks = sides["asks"]
    if not bids or not asks:
        return "缺少买侧或卖侧档位"
    stamps = {row["stamp"] for row in (*bids, *asks)}
    if len(stamps) != 1:
        return "盘口时间不一致"
    for rows, side in ((bids, -1), (asks, 1)):
        previous = None
        for row in sorted(rows, key=lambda v: v["band"]):
            if not (0 < row["band"] <= 1.0 and 0 < row["px"] < math.inf and 0 < row["quantity"] < math.inf):
                return "盘口价格或数量无效"
            if previous:
                if row["band"] == previous["band"]:
                    return "档位重复"
                if row["quantity"] < previous["quantity"]:
                    return "较宽档位的累计量减少"
                if side * (row["px"] - previous["px"]) < -1e-9 * previous["px"]:
                    return "较宽档位的累计均价反向移动"
            previous = row
    if max(q["px"] for q in bids) >= min(q["px"] for q in asks):
        return "盘口均价倒挂或相等"
    return None


def rejected_levels(order):
    ignored = dict(order.get("excluded_bands", {}))
    for lag, sides in order.get("bands", {}).items():
        issue = inspect_depth(sides)
        if issue:
            ignored[lag] = issue
    return ignored


def verified_slots(order):
    rejected = rejected_levels(order)
    return {
        lag: row
        for lag, row in order["slots"].items()
        if lag not in rejected or row.get("source") == "aggTrades"
    }
