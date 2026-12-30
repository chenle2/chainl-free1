from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np

from .feedback import require


@dataclass(frozen=True)
class Entry:
    start: int
    symbol: str
    side: int
    quantity: float
    price: float
    first_exit: int
    exit_reason: int
    end: int
    gross: float
    fee: float
    funding: float
    net: float

    @property
    def key(self):
        return self.start, self.symbol, self.side

    def value(self, quantity):
        require(self.quantity > 0 and abs(quantity) <= self.quantity + 1e-7, "分摊超过已成交额")
        return np.array([self.gross, self.fee, self.funding, self.net]) * quantity / self.quantity


def reconstruct(orders, pieces, asset, tolerance):
    first = {}
    live = {}
    for r in orders:
        at, col, side, why = int(r[0]), int(r[1]), int(np.sign(r[2])), int(r[6])
        name, _ = asset(at, col)
        if not why:
            live[col] = (at, name, side)
            continue
        require(1 <= why <= 4 and col in live and live[col][1:] == (name, -side), "持仓与减仓无法关联")
        first.setdefault(live[col], (at, why))
    trades = {}
    for p in pieces:
        key = (int(p[0]), p[3], int(p[4]))
        require(p[0] == p[1] and p[5] == 0 and key not in trades and key in first, "开仓匹配异常")
        item = Entry(*key, float(p[7]), float(p[8]), *first[key], int(p[2]), *map(float, p[16:20]))
        require(
            item.quantity > 0
            and item.start <= item.first_exit <= item.end
            and abs(item.gross - item.fee - item.funding - item.net) < tolerance,
            "分项成本异常",
        )
        trades[key] = item
    require(first.keys() == trades.keys(), "未匹配的成交")
    return trades


def compare_entries(before, after, suppressed, tolerance):
    totals = defaultdict(list)
    details = []

    def save(tag, left, right, amount, effect, code):
        a = left or right
        require(
            amount > 0 and abs(effect[0] - effect[1] - effect[2] - effect[3]) < tolerance, "明细差异未核平"
        )
        totals[tag].append(effect)
        details.append(
            [
                *a.key,
                tag,
                code,
                amount,
                left.quantity if left else 0,
                right.quantity if right else 0,
                left.first_exit if left else None,
                right.first_exit if right else None,
                left.end if left else None,
                right.end if right else None,
                *effect,
            ]
        )

    for key in sorted(set(before) | set(after)):
        a = before.get(key)
        b = after.get(key)
        block = suppressed.get(key, 0)
        if not b:
            tag = {1: "首警缺席", 2: "延续缺席"}.get(block, "其余缺席")
            save(tag, a, None, a.quantity, a.value(-a.quantity), block)
            continue
        if not a:
            save("新增成交", None, b, b.quantity, b.value(b.quantity), block)
            continue
        require(abs(a.price - b.price) <= tolerance, "相同成交时间与方向的入场价不同")
        common = min(a.quantity, b.quantity)
        flag = suppressed.get((b.first_exit, b.symbol, b.side), 0)
        delta = b.value(common) - a.value(common)
        if flag and b.exit_reason == 1 and b.first_exit < a.first_exit:
            tag = "预警提前退出"
        elif b.first_exit < a.first_exit:
            tag = "其余提前退出"
        elif b.first_exit > a.first_exit:
            tag = "延后退出"
        elif abs(delta[3]) >= tolerance or a.end != b.end:
            tag = "同刻开始退出"
        else:
            tag = "共同数量无变化"
        save(tag, a, b, common, delta, flag)
        if a.quantity != b.quantity:
            extra = b.value(b.quantity - common) - a.value(a.quantity - common)
            save("数量差额", a, b, abs(a.quantity - b.quantity), extra, block)
    rows = []
    for name, items in sorted(totals.items()):
        summed = np.stack(items).sum(0)
        pnl = [v[3] for v in items]
        rows.append(
            [
                name,
                len(pnl),
                sum(x > tolerance for x in pnl),
                sum(x < -tolerance for x in pnl),
                fsum(x for x in pnl if x > 0),
                fsum(x for x in pnl if x < 0),
                *summed,
            ]
        )
    components = np.zeros(4)
    for item in rows:
        components += item[-4:]

    def cost(trades):
        return np.array(
            [fsum(getattr(v, k) for v in trades.values()) for k in ("gross", "fee", "funding", "net")]
        )

    np.testing.assert_allclose(components, cost(after) - cost(before), atol=tolerance, rtol=0)
    return rows, details
