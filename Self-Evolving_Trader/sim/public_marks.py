from __future__ import annotations

import math
from dataclasses import dataclass, field

from .feedback import require, stable_sum
from .paper import executable


@dataclass
class Holding:
    order: dict
    pieces: list = field(default_factory=list)
    due: bool = False
    reason: str = ""
    maximum: float = 0.0
    minimum: float = 0.0
    cost: float = 0.0
    ambiguous: bool = False

    @property
    def left(self):
        return max(0.0, float(self.order["qty"]) - stable_sum(v["qty"] for v in self.pieces))

    @property
    def side(self):
        return int(self.order["side"])

    def sell(self, ms, qty, price, fee, reason):
        require(
            self.order["snapshot"] <= ms and price > 0 and 0 < qty <= self.left + 1e-9,
            "平仓价格、时点或数量异常",
        )
        self.pieces.append(
            {
                "time": ms,
                "qty": qty,
                "price": price,
                "fee": qty * price * fee,
                "gross": self.side * qty * (price - float(self.order["entry"])),
                "reason": reason,
            }
        )

    def value(self, price, fee, slippage):
        entry = float(self.order["entry"])
        gross = stable_sum(v["gross"] for v in self.pieces)
        commission = float(self.order["fee"]) + stable_sum(v["fee"] for v in self.pieces)
        reserve = self.left * (
            price * (fee + slippage) + max(float(self.order["tick"]) * 0.5, price * 0.0002)
        )
        return gross + self.side * self.left * (price - entry) - commission - reserve - self.cost

    def minute(self, stamp, mark, trade, rates, spec):
        fee, slip = spec["交易费"] / 1e4, spec["滑点"] / 1e4
        if (stamp + 60) * 1000 <= self.order["snapshot"]:
            return 0.0
        if self.left < 1e-9:
            return self.value(float(mark[3]), fee, slip)
        for ms, rate, price in rates:
            if stamp * 1000 <= ms < (stamp + 60) * 1000 and ms > self.order["snapshot"]:
                require(price > 0 or rate == 0, "缺少资金费标记价格")
                self.cost += self.side * self.left * price * rate
        stop = float(self.order["stop"])
        if self.due:
            side = int(self.side < 0)
            volume = float(trade[4 + side])
            step = float(self.order["step"])
            qty = min(self.left, math.floor(volume * spec["成交比例"] / step + 1e-9) * step)
            if qty > 0:
                mid = float(trade[6 + side]) / volume
                price = mid - self.side * (max(mid * 0.0002, float(self.order["tick"]) * 0.5) + mid * slip)
                if self.reason == "单笔保护" and (price - stop) * self.side > 0.0:
                    price = stop
                self.sell((stamp + 60) * 1000, qty, price, fee, self.reason)
        elif self.left > 1e-9:
            breach = mark[2] <= stop if self.side > 0 else mark[1] >= stop
            if breach:
                self.due = True
                self.reason = "单笔保护"
                self.ambiguous = stamp * 1000 < self.order["snapshot"]
        net = self.value(float(mark[3]), fee, slip)
        self.maximum = max(self.maximum, net)
        self.minimum = min(self.minimum, net)
        return net

    def close(self, book, spec, rates):
        fee = spec["交易费"] / 1e4
        costs = {"slippage": spec["滑点"], "spread": 0.0}
        ms = int(book["received"])
        if self.left >= 1e-9:
            require(book["timely"] and ms > self.order["snapshot"], "结算盘口迟到")
            for when, rate, price in rates:
                if ms // 60000 * 60000 <= when <= ms and when > self.order["snapshot"]:
                    require(price > 0 or rate == 0, "平仓分钟资金费缺少标记价格")
                    self.cost += self.side * self.left * price * rate
            price = executable(book["book"], -self.side * self.left, costs)
            stop = float(self.order["stop"])
            if self.reason == "单笔保护" and (price - stop) * self.side > 0:
                price = stop
            self.sell(ms, self.left, price, fee, self.reason or "到期")
        gross = stable_sum(v["gross"] for v in self.pieces)
        commission = float(self.order["fee"]) + stable_sum(v["fee"] for v in self.pieces)
        net = gross - commission - self.cost
        require(abs(self.value(0.0, fee, 0.0) - net) < 1e-7, "交易净收益不一致")
        return {
            "symbol": self.order["symbol"],
            "net": net,
            "gross": gross,
            "fee": commission,
            "funding": self.cost,
            "maximum": max(net, self.maximum),
            "minimum": min(net, self.minimum),
            "firstMinuteUnclear": self.ambiguous,
            "entries": self.order,
            "exits": self.pieces,
        }


def settle(account, start, markets, books, spec):
    active = {v["symbol"]: Holding(v) for v in account["trades"]}
    require(len(active) == len(account["trades"]) <= 2, "单标的持仓重复或超出上限")
    totals = []
    horizon = max((int(books[k]["received"]) // 60000 * 60 for k in active), default=start)
    done = {}
    for stamp in range(start, horizon, 60):
        value = 0.0
        for name, holding in active.items():
            trade, mark, rates = markets[name]
            if stamp >= int(books[name]["received"]) // 60000 * 60:
                if name not in done:
                    done[name] = holding.close(books[name], spec, rates)
                value += done[name]["net"]
                continue
            i = (stamp - start) // 60
            require(0 <= i < len(trade) and i < len(mark), "分钟行情缺失")
            value += holding.minute(stamp, mark[i], trade[i], rates, spec)
        totals.append([stamp + 60, value])
        if value <= -spec["日损"]:
            for v in active.values():
                if v.left > 1e-9 and not v.due and v.order["snapshot"] < (stamp + 60) * 1000:
                    v.due = True
                    v.reason = "账户日损"
                    v.ambiguous = stamp * 1000 < v.order["snapshot"]
    for name, holding in active.items():
        if name not in done:
            done[name] = holding.close(books[name], spec, markets[name][2])
    sums = {k: stable_sum(v[k] for v in done.values()) for k in ("net", "gross", "fee", "funding")}
    require(abs(sums["net"] - sums["gross"] + sums["fee"] + sums["funding"]) < 1e-7, "账户复核失败")
    return {
        **sums,
        "nav": spec["预算"] + sums["net"],
        "valid": not any(v["firstMinuteUnclear"] for v in done.values()),
        "legs": done,
        "path": totals,
        "skipped": account["skipped"],
    }
