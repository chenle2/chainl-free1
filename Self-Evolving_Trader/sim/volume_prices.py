from __future__ import annotations

import numpy as np


def execution_window(records, volume, stamp, lag, participation, minutes, closing_minutes):
    if (
        not 0.0 < participation <= 1.0
        or not 1 <= minutes <= 57
        or not 1 <= closing_minutes <= 59
        or minutes + closing_minutes > 57
    ):
        raise ValueError("成交参与率或执行时长有误")
    if not np.isfinite(volume) or volume == 0.0 or lag not in (0, 60, 180) or stamp % 3600 not in (0, 3599):
        raise ValueError("模拟委托数量或生效时间不正确")
    terminal = stamp % 3600 == 3599
    start = stamp + 1 - 60 * closing_minutes if terminal else stamp + lag
    end = stamp + 1 if terminal else start + minutes * 60
    if start < records.opening or end > records.stop:
        return None
    selected = slice((start - records.opening) // 60, (end - records.opening) // 60)
    side = int(volume > 0)
    available = records.quantity[selected, side] * participation
    quote = records.value[selected, side] * participation
    size = abs(volume)
    capacity = np.cumsum(available)
    if capacity[-1] < size:
        return None
    if terminal:
        return float(quote.sum() / capacity[-1]), stamp, "close"
    offset = int(np.searchsorted(capacity, size))
    before = capacity[offset - 1] if offset else 0.0
    rest = size - before
    value = quote[:offset].sum() + rest * quote[offset] / available[offset]
    when = start + 60 * (offset + 1) - 1
    return float(value / size), when, "minute" if offset == 0 else "extended"


class MinutePrices:
    def __init__(self, markets, participation, minutes, closing_minutes):
        self.markets = markets
        self.participation = participation
        self.minutes = minutes
        self.closing_minutes = closing_minutes

    def get(self, stamp, symbol, quantity, lag):
        current = self.markets.get(symbol)
        if current is None:
            return None
        return execution_window(
            current, quantity, stamp, lag, self.participation, self.minutes, self.closing_minutes
        )
