from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .feedback import require


@dataclass
class Chain:
    name: str
    initial: np.ndarray
    left: float
    basis: float
    pieces: list = field(default_factory=list)
    closes: list = field(default_factory=list)
    funding: float = 0.0
    paid: float = 0.0

    def add(self, row, step, mode, tolerance):
        before = self.initial
        total = self.left + row[2]
        require(
            row[6] == 5
            and not self.closes
            and self.left * row[2] > 0
            and row[0] > self.pieces[-1][0]
            and row[0] // 3600 == before[0] // 3600
            and not self.funding,
            "补足顺序有误",
        )
        require(
            before[6] in (0, 6)
            and abs(row[14] - before[14]) < tolerance
            and row[10] == before[10]
            and row[11] == before[11],
            "冻结的价格或数量发生变化",
        )
        require(
            abs(total) <= before[11] + step * 1e-7
            and abs(abs(total) - row[12]) < max(tolerance, step * 1e-7),
            "新的累计数量有误",
        )
        require((row[13] - self.pieces[-1][13]) * np.sign(total) >= -1e-12, "补足后放宽保护")
        self.paid += abs(row[2]) * row[3]
        require(self.paid <= before[10] + tolerance and bool(mode), "突破预留金额")
        self.basis = self.paid / abs(total)
        require(abs(row[9] - self.basis) <= tolerance * max(1.0, self.basis), "成本价重置")
        self.left = total
        self.pieces.append(row)

    def exit(self, row, step, tolerance):
        require(row[2] * self.left < 0 and abs(row[2]) <= abs(self.left) + step * 1e-6, "超出原始持有数量")
        require(abs(row[5] + row[2] * (row[3] - self.basis)) < tolerance, "实际减仓毛额不符")
        self.closes.append(row)
        self.left += row[2]
        if abs(self.left) < step * 1e-6:
            self.left = 0.0

    def split(self, context, tolerance):
        require(not self.left and self.closes and self.pieces, "交易尚未完成")
        total = math.fsum(abs(v[2]) for v in self.pieces)
        np.testing.assert_allclose(sum(abs(v[2]) for v in self.closes), total, rtol=1e-12, atol=tolerance)
        exit_value = math.fsum(abs(v[2]) * v[3] for v in self.closes)
        fees = math.fsum(v[4] for v in self.closes)
        net = (
            math.fsum(v[5] - v[4] for v in self.closes) - math.fsum(v[4] for v in self.pieces) - self.funding
        )
        final = int(self.closes[-1][0])
        split = []
        for leg in self.pieces:
            share = abs(leg[2]) / total
            reference, flow = context(int(leg[0]), int(leg[1]), self.name)
            side = int(np.sign(leg[2]))
            gross = leg[2] * (exit_value / total - leg[3])
            trade_cost = leg[4] + share * fees
            charge = share * self.funding
            amount = gross - trade_cost - charge
            crossed = side * (reference / self.initial[3] - 1) if reference and leg[6] == 5 else None
            align = side * flow if flow is not None else None
            split.append(
                [
                    int(self.initial[0]),
                    int(leg[0]),
                    final,
                    self.name,
                    side,
                    int(leg[6]),
                    int(leg[15]),
                    abs(leg[2]),
                    leg[3],
                    abs(leg[2]) * leg[3],
                    self.initial[10],
                    self.initial[11],
                    abs(self.initial[2]) / self.initial[11],
                    leg[13],
                    crossed,
                    align,
                    gross,
                    trade_cost,
                    charge,
                    amount,
                    net,
                ]
            )
        require(abs(sum(v[-2] for v in split) - net) < tolerance, "拆分成交与原始净额不同")
        return split


def allocate_fills(orders, ledger, state, market, funding, context, params, mode):
    initial = params["初始"]
    origin = params["起点"]
    tolerance = params["容差"]
    balance = initial
    cash = np.zeros((len(ledger), 7))
    last = origin // 3600
    positions = {}
    pieces = []
    for row in orders:
        stamp = int(row[0])
        col = int(row[1])
        hour = stamp // 3600
        require(hour >= last and math.isfinite(row[3]) and row[3] > 0, "成交顺序或价格不符")
        if hour > last and positions:
            for j, holding in positions.items():
                for t, rate in funding(last + 1, hour, j, holding.name):
                    cost = holding.left * rate
                    holding.funding += cost
                    cash[(t - origin) // 86400, 2] += cost
                    balance -= cost
        last = hour
        day = (stamp - origin) // 86400
        name, step = market(stamp, col)
        kind = int(row[6])
        actual = abs(row[2]) * row[3]
        require(
            abs(row[2] / step - round(row[2] / step)) < max(1e-7, abs(row[2] / step) * 1e-12),
            "数量未按单位取整",
        )
        if kind in (0, 6):
            require(
                col not in positions
                and abs(row[2]) <= row[11] + tolerance
                and (not mode or actual <= row[10] + tolerance),
                "重复或超额开仓",
            )
            account = Chain(name, row, row[2], row[3], paid=actual)
            account.pieces.append(row)
            positions[col] = account
            cash[day, 3] += 1
        elif kind == 5:
            require(col in positions and name == positions[col].name, "补入账户变化")
            positions[col].add(row, step, mode, tolerance)
        else:
            require(
                col in positions and name == positions[col].name and kind in (1, 2, 3, 4),
                "平仓资产或原因不明",
            )
            held = positions[col]
            held.exit(row, step, tolerance)
            cash[day, 4] += 1
            if not held.left:
                pieces.extend(held.split(context, tolerance))
                del positions[col]
        if kind in (5, 6):
            cash[day, 5] += 1
            cash[day, 6] += actual
        cash[day, 0] += row[5]
        cash[day, 1] += row[4]
        balance += row[5] - row[4]
        require(abs(balance - row[7]) < tolerance, "逐笔复核余额偏差")
    require(not positions, "持仓没有全部核销")
    np.testing.assert_allclose(cash, ledger[:, [2, 3, 4, 5, 6, 23, 24]], atol=tolerance, rtol=0)
    np.testing.assert_allclose(
        initial + np.cumsum(cash[:, 0] - cash[:, 1] - cash[:, 2]), ledger[:, 1], atol=tolerance, rtol=0
    )
    require(
        abs(sum(r[-2] for r in pieces) + initial - balance) < tolerance and abs(balance - state) < tolerance,
        "全部持仓未核平",
    )
    return pieces
