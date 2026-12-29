from __future__ import annotations

import numpy as np

from .feedback import require


def loss_scene(reference, alternative, peak):
    require(reference[0] > 0 and abs(reference[0] - alternative[0]) < 1e-7, "日初金额不一致")
    for row in (reference, alternative):
        require(row[1] > 0 and abs(row[1] - row[0] - row[13]) < 1e-6, "账本未完成结算")
    before, after = reference[13], alternative[13]
    delta = after - before
    require(
        peak >= -1e-7
        and abs(
            delta
            - (alternative[2] - reference[2])
            + (alternative[3] - reference[3])
            + (alternative[4] - reference[4])
        )
        < 1e-6,
        "日损核对有误",
    )
    if reference[5] == 0:
        return "未开仓"
    if np.isclose(before, after, atol=1e-7, rtol=0):
        return "成交净额相同"
    if before > 0 and after < 0:
        return "错过后续盈利"
    if after > 0 and before < 0:
        return "保留原有利润"
    if delta > 0:
        return "减少亏损" if before < 0 else "增加盈利"
    if after >= 0:
        return "减少盈利"
    if peak > 0:
        return "盈利回落后亏损扩大"
    return "亏损扩大"
