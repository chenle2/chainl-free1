from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ExitFill:
    filled: float
    remaining: float
    notional: float
    last_second: int | None


def scheduled_exit(records, delta, step, close, minutes, participation):
    if type(minutes) is not int or not 1 <= minutes <= 42 or type(close) is not int or close % 3600 != 3599:
        raise ValueError("预定平仓时间与普通调仓重叠或标记无效")
    if not 0 < step < math.inf or not math.isfinite(delta) or delta == 0 or not 0 < participation <= 1:
        raise ValueError("平仓数量、精度或参与率无效")
    lots = abs(delta) / step
    if not math.isfinite(lots) or abs(lots - round(lots)) > 1.0e-6 or lots < 0.5:
        raise ValueError("待平仓数量未按合约精度对齐")
    start = close + 1 - minutes * 60
    if start < records.opening or close >= records.stop or (start - records.opening) % 60:
        raise ValueError("预定平仓区间缺少分钟数据")
    left = (start - records.opening) // 60
    pending = round(lots)
    side = int(delta > 0)
    amount = 0.0
    last = None
    for j in range(left, left + minutes):
        qty = records.quantity[j, side]
        value = records.value[j, side]
        if not 0 <= qty < math.inf or not 0 <= value < math.inf or (qty == 0) != (value == 0):
            raise ValueError("平仓方向成交量与成交额不符")
        filled = min(pending, math.floor(qty * participation / step + 1.0e-9))
        if filled == 0:
            continue
        pending -= filled
        amount += filled * step * value / qty
        last = records.opening + (j + 1) * 60 - 1
        if pending == 0:
            break
    done = round(lots) - pending
    return ExitFill(
        math.copysign(done * step, delta), math.copysign(pending * step, delta), float(amount), last
    )
