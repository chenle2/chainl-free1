from __future__ import annotations

import numpy as np

from .feedback import require


def split_change(original, changed, modified_threshold, modified_opening):
    require(
        abs(original[0] - modified_threshold[0]) < 1e-7 and abs(changed[0] - modified_opening[0]) < 1e-7,
        "日初对照不同",
    )
    for row in (original, changed, modified_threshold, modified_opening):
        require(row[0] > 0 and row[1] > 0 and abs(row[1] - row[0] - row[13]) < 1e-6, "日内现金不符")
    a, b, c, d = (v[13] for v in (original, changed, modified_threshold, modified_opening))
    direct = 0.5 * ((c - a) + (b - d))
    carry = 0.5 * ((d - a) + (b - c))
    require(abs(b - a - direct - carry) < 1e-7, "当日损益变化未分清")
    if abs(original[0] - changed[0]) < 1e-10:
        require(abs(carry) < 1e-6, "相同起点出现资金传导")
    same = all(
        np.allclose(x[[2, 3, 4, 5, 6, 7, 8, 10, 13]], y[[2, 3, 4, 5, 6, 7, 8, 10, 13]], rtol=0, atol=1e-8)
        for x, y in ((original, modified_threshold), (changed, modified_opening))
    )
    require(not same or abs(direct) < 1e-7, "相同成交出现当日增量")
    return [
        original[0],
        changed[0],
        a,
        b,
        c,
        d,
        b - a,
        direct,
        carry,
        int(not same),
        a / original[0],
        b / changed[0],
    ]
