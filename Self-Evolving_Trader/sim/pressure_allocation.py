from __future__ import annotations

import numpy as np

from .feedback import require
from .reference_selection import window_sum


def scale_plans(net, valid, spec):
    require(net.ndim == 1 and net.shape == valid.shape and np.isfinite(net[valid]).all(), "未到期的参考结果")
    lag = spec["隔离"]
    pre = spec["前期天数"]
    primary = spec["常规倍数"]
    smaller = spec["缩小"]
    larger = spec["放大"]
    require(0 < smaller < primary < larger <= spec["杠杆"] and lag >= 1, "目标名义额度超出范围")
    ends = np.arange(pre, len(net)) - lag
    measures = []
    for length in spec["参考"]:
        values = window_sum(np.where(valid, net, 0)[None, :], ends, length)[0]
        seen = window_sum(valid[None, :], ends, length)[0]
        measures.append(np.where(seen == length, values, np.nan))
    near, far = measures
    a = near <= 0
    b = far <= 0
    ready = np.isfinite(near) & np.isfinite(far)
    phase = ready & a & ~b
    rebound = ready & b & ~a
    growing = ready & ~a & ~b
    held = ready & a & b
    active = ~held
    label = np.select([phase, rebound, growing, held], [1, 2, 3, 4], default=0)
    plans = np.full((len(spec["调节"]), len(ends)), primary)
    plans[1] = smaller
    plans[2, phase] = smaller
    plans[3, rebound] = smaller
    plans[4, phase | rebound] = smaller
    plans[5, growing] = larger
    plans[6, growing] = larger
    plans[6, phase | rebound] = smaller
    plans[7] = larger
    for i, days in ((8, 7), (9, 30)):
        plans[i, days:] = plans[2, :-days]
    return np.column_stack([near, far]), label, active, plans


def size_breaches(ledger, multipliers, initial, fraction):
    require(len(ledger) == len(multipliers) and 0 <= fraction <= 1 and initial > 0, "额度范围不匹配")
    settled = ledger[:, 1] > 0
    cash = ledger[:, 0]
    amount = np.minimum(cash, initial) + fraction * np.maximum(cash - initial, 0.0)
    ceiling = amount * multipliers
    over = settled & (ledger[:, 21] > ceiling + 1e-6)
    require(not ((ledger[:, 10] > ceiling + 1e-6) & settled).any(), "新增下单超出参与额度")
    return int(over.sum()), float(np.maximum(0.0, ledger[over, 21] - ceiling[over]).max(initial=0.0))
