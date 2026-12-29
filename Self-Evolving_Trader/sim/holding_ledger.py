from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .feedback import require


@dataclass
class Exposure:
    start: int
    col: int
    symbol: str
    quantity: float
    live: float
    entry: float
    reference: float
    fee: float
    charge: float = field(init=False, default=0.0)
    gross: float = field(init=False, default=0.0)
    exits: int = field(init=False, default=0)
    volume: float = field(init=False, default=0.0)
    benchmark: float = field(init=False, default=0.0)
    exit_cost: float = field(init=False, default=0.0)
    known: bool = field(init=False, default=True)

    def reduce(self, qty, px, fee, gross, reference, unit, tolerance):
        require(qty * self.live < 0 and abs(qty) <= abs(self.live) + unit * 1e-7, "平仓方向或数量有误")
        require(abs(-qty * (px - self.entry) - gross) < tolerance, "成交损益差异")
        self.known = self.known and 0 < reference < math.inf
        if self.known:
            self.benchmark -= qty * (reference - self.reference)
            self.exit_cost -= qty * (px - reference)
        self.volume += abs(qty) * px
        self.live += qty
        self.fee += fee
        self.gross += gross
        self.exits += 1
        if abs(self.live) < unit * 1e-7:
            self.live = 0.0

    def close(self, end, why, peak, dip, params):
        require(self.live == 0.0 and self.exits > 0 and self.start <= end, "尚有在途数量")
        sign = 1 if self.quantity > 0 else -1
        paid = self.quantity * (self.reference - self.entry) if self.known else None
        movement = self.benchmark if self.known else None
        exit_effect = self.exit_cost if self.known else None
        if self.known:
            require(
                abs(self.gross - paid - exit_effect - movement) < params["容差"], "价格差额与成交损益不符"
            )
        net = self.gross - self.charge - self.fee
        if net >= 0:
            reason = "净盈利" if net > 0 else "持平"
        elif not self.known:
            reason = "价格依据缺失"
        elif self.gross >= 0:
            reason = "资金费后转亏" if self.gross >= self.fee else "扣费后转亏"
        elif movement >= 0:
            reason = "成交价差后转亏"
        else:
            reason = "持有方向不利"
        carry = (end + params["偏移"]) // 86400 - (self.start + params["偏移"]) // 86400
        flag = bool(peak is not None and peak >= params["浮盈阈值"] and net < 0)
        return [
            self.start,
            end,
            self.symbol,
            sign,
            abs(self.quantity),
            self.entry,
            self.volume / abs(self.quantity),
            self.entry * abs(self.quantity),
            self.exits,
            why,
            carry,
            (end - self.start) // 60,
            movement,
            paid,
            exit_effect,
            self.gross,
            self.fee,
            self.charge,
            net,
            peak,
            dip,
            int(flag),
            reason,
        ]


def audit(fills, days, reference, funding, extrema, params):
    start = params["窗口起点"]
    initial = params["初始"]
    tolerance = params["容差"]
    require(np.all(np.diff(fills[:, 0]) >= 0), "成交时间逆序")
    daily = np.zeros((len(days), 5))
    current = {}
    completed = []
    previous = start // 3600
    cash = initial
    for r in fills:
        stamp, column, qty, price, cost, benefit, reason, balance, _, basis = r
        stamp = int(stamp)
        column = int(column)
        hour = stamp // 3600
        if current and hour > previous:
            for j, item in current.items():
                rates = funding(previous + 1, hour, j, item.symbol)
                for moment, debit in rates:
                    payment = debit * item.live
                    require(
                        previous * 3600 < moment <= stamp and math.isfinite(payment), "资金费时间或价格异常"
                    )
                    item.charge += payment
                    cash -= payment
                    daily[(moment - start) // 86400, 2] += payment
        previous = hour
        name, unit, quote = reference(stamp, column)
        day = (stamp - start) // 86400
        require(
            0 <= day < len(days)
            and stamp % 60 == 0
            and unit > 0
            and price > 0
            and cost >= 0
            and abs(qty) > 0,
            "成交记录异常",
        )
        require(abs(qty / unit - round(qty / unit)) < max(1e-7, abs(qty / unit) * 1e-13), "成交步长有误")
        daily[day, 0] += benefit
        daily[day, 1] += cost
        daily[day, 3 + int(reason != 0)] += 1
        cash += benefit - cost
        require(abs(cash - balance) < tolerance, "逐笔账户余额无法还原")
        if not reason:
            require(column not in current and abs(benefit) < 1e-10 and basis == price, "开仓记录重复")
            exposure = Exposure(stamp, column, name, qty, qty, price, quote, cost)
            exposure.known = bool(0 < quote < math.inf)
            current[column] = exposure
            continue
        require(column in current, "存在没有入场的平仓")
        position = current[column]
        require(
            name == position.symbol and basis == position.entry and reason in (1, 2, 3, 4), "平仓对应错误"
        )
        position.reduce(qty, price, cost, benefit, quote, unit, tolerance)
        if not position.live:
            high, low = extrema(position, stamp)
            completed.append(position.close(stamp, int(reason), high, low, params))
            del current[column]
    require(not current, "还有未平持仓")
    np.testing.assert_allclose(daily, days[:, [2, 3, 4, 5, 6]], atol=tolerance, rtol=0)
    np.testing.assert_allclose(
        initial + np.cumsum(daily[:, 0] - daily[:, 1] - daily[:, 2]), days[:, 1], atol=tolerance, rtol=0
    )
    require(abs(sum(v[18] for v in completed) - cash + initial) < tolerance, "持仓汇总与到账不同")
    return completed
