from __future__ import annotations

from collections import defaultdict
import json
import math

import numpy as np

from microstructure.depth_integrity import rejected_levels
from .basket import timestamp, utc
from .depth_cost import execution_cost


def tape_price(slot, size):
    path = np.asarray(slot["curve"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all() or np.any(path[:, :2] <= 0):
        raise ValueError("聚合成交档案无效")
    if np.any(np.diff(path[:, 2]) < 0):
        raise ValueError("成交顺序异常")
    running = np.cumsum(path[:, 0])
    if running[-1] < size:
        return None
    i = int(np.searchsorted(running, size))
    price = path[:i, 0] @ path[:i, 1]
    remaining = size - (running[i - 1] if i else 0)
    return float((price + remaining * path[i, 1]) / size), int(path[i, 2]) // 1000


class SampledPrices:
    def __init__(self):
        self.depth = defaultdict(dict)
        self.tape = defaultdict(dict)
        self.excluded = {}

    def reject(self, stamp, symbol, lag, reason):
        self.excluded[(stamp, symbol, lag)] = reason
        for side in (True, False):
            self.depth.pop((stamp, symbol, side, lag), None)

    def add_level(self, key, level):
        stamp, symbol, side, lag = key
        if (stamp, symbol, lag) in self.excluded:
            return
        band = level["band"]
        if not 0 < band <= 1 or not 0 < level["px"] < math.inf or not 0 < level["quantity"] < math.inf:
            raise ValueError("公开盘口价格或深度无效")
        opposite = self.depth.get((stamp, symbol, not side, lag), {})
        for point in opposite.values():
            if level["stamp"] != point["stamp"]:
                self.reject(stamp, symbol, lag, "盘口时间不一致")
                return
            bid, ask = (point, level) if side else (level, point)
            if bid["px"] >= ask["px"]:
                self.reject(stamp, symbol, lag, "盘口均价倒挂或相等")
                return
        other = self.depth[key].setdefault(band, level)
        if other != level:
            raise ValueError("相同时点与档位的盘口不一致")

    def add_curve(self, key, slot):
        window = slot.get("seconds", 30)
        series = slot["curve"]
        fraction = slot.get("fraction")
        if not 1 <= window <= 900 or not series or (fraction is not None and not 0 < fraction <= 1):
            raise ValueError("聚合成交区间或参与比例无效")
        previous = self.tape[key].get(window)
        if previous:
            n = min(len(series), len(previous["curve"]))
            old_fraction = previous.get("fraction")
            if (old_fraction is not None and fraction is not None and old_fraction != fraction) or previous[
                "curve"
            ][:n] != series[:n]:
                raise ValueError("同一窗口的聚合成交记录不一致")
            if len(previous["curve"]) >= len(series):
                return
        self.tape[key][window] = slot

    def add(self, entry):
        if len(entry["sha256"]) != 64:
            raise ValueError("缺少行情来源摘要")
        for order in entry["orders"]:
            for lag, reason in rejected_levels(order).items():
                self.reject(timestamp(order["time"]), order["symbol"], int(lag), reason)
            for lag, slot in order.get("partial_curves", {}).items():
                if lag in order["slots"] or slot.get("source") != "aggTrades" or slot.get("fraction") is None:
                    raise ValueError("可用成交量与完整成交记录冲突")
                if tape_price(slot, abs(order["delta"])) is not None:
                    raise ValueError("已能全额成交的曲线被标为部分成交量")
                key = (timestamp(order["time"]), order["symbol"], order["delta"] > 0, int(lag))
                self.add_curve(key, slot)
            for lag, sides in order.get("bands", {}).items():
                for side, buying in (("asks", True), ("bids", False)):
                    key = (timestamp(order["time"]), order["symbol"], buying, int(lag))
                    for level in sides[side]:
                        self.add_level(key, level)
            for lag, slot in order["slots"].items():
                key = (timestamp(order["time"]), order["symbol"], order["delta"] > 0, int(lag))
                if slot.get("source") == "aggTrades":
                    if slot.get("curve"):
                        self.add_curve(key, slot)
                    continue
                self.add_level(key, slot)

    def store(self, path):
        for file in sorted(path.glob("*.json")):
            self.add(json.loads(file.read_text()))

    def get(self, stamp, symbol, quantity, lag):
        key = (stamp, symbol, quantity > 0, lag)
        size = abs(quantity)
        point = None
        for _, slot in sorted(self.depth.get(key, {}).items()):
            if size <= slot["quantity"]:
                point = (slot["px"], slot["stamp"], "book")
                break
        window = 31
        if point is None:
            for seconds, block in sorted(self.tape.get(key, {}).items()):
                trades = tape_price(block, size)
                if trades:
                    point = (*trades, "tape" if seconds <= 30 or trades[1] < stamp + lag + 30 else "extended")
                    window = seconds
                    break
        if point is None:
            return None
        delay = point[1] - stamp
        valid = -45 <= delay <= 0 if stamp % 3600 == 3599 else lag <= delay < lag + window
        if not valid:
            raise ValueError("行情时间超出成交区间")
        return point


class Pricing:
    def __init__(self, samples, costs, lag, extra):
        self.samples = samples
        self.costs = costs
        self.lag = lag
        self.extra = extra
        self.records = []
        self.missing = []
        self.totals = defaultdict(float)
        self.counts = defaultdict(int)

    def __call__(self, stamp, symbol, delta, base, volume, estimated, active):
        quote = self.samples.get(stamp, symbol, delta, self.lag) if active else None
        amount = abs(delta) * base
        observed = None
        value = None
        if quote:
            value, seen, source = quote
            observed = utc(seen)
            cost = execution_cost(
                delta, base, value, volume, self.costs["slippage"], self.costs["commission"]
            )
        elif not active:
            source = "expired"
            cost = estimated
        else:
            source = "estimated"
            self.missing.append([utc(stamp), symbol, delta, base])
            cost = estimated + amount * self.extra / 1.0e4
        self.records.append([utc(stamp), symbol, delta, base, source, observed, value, cost])
        self.counts[source] += 1
        self.totals[source] += amount
        return cost
