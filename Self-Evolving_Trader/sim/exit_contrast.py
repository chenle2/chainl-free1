from __future__ import annotations

import numpy as np

from .feedback import require
from .realized_days import streak


def outcome(ledger, goal):
    actual = ledger[:, 13]
    qualifying = actual >= goal
    triggered = ledger[:, 12] == 1
    return np.array(
        [
            actual.sum(),
            qualifying.sum(),
            streak(qualifying)[0],
            triggered.sum(),
            (triggered & ~qualifying).sum(),
            actual.min(),
            ledger[:, 9].max(),
        ]
    )


def contrast(primary, alternative, initial, goal):
    require(
        primary.shape == alternative.shape and primary.ndim == 2 and primary.shape[1] == 17, "账本行列有误"
    )
    for ledger in (primary, alternative):
        require(
            (ledger[:, 1] > 0).all() and abs(ledger[0, 0] - initial) < 1e-7,
            "仅比较相同初始资金且已结清的窗口",
        )
        np.testing.assert_allclose(ledger[1:, 0], ledger[:-1, 1], rtol=0, atol=1e-6)
        np.testing.assert_allclose(ledger[:, 1] - ledger[:, 0], ledger[:, 13], rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            ledger[:, 2] - ledger[:, 3] - ledger[:, 4], ledger[:, 13], rtol=0, atol=1e-6
        )
    a, b = primary[:, 13], alternative[:, 13]
    gained = (a < goal) & (b >= goal)
    lost = (a >= goal) & (b < goal)
    slipped = (a < goal) & (primary[:, 12] == 1)
    failed = (b < goal) & (alternative[:, 12] == 1)
    changed = abs(a - b) > 1e-7
    require(int(gained.sum() - lost.sum()) == int((b >= goal).sum() - (a >= goal).sum()), "达标增量不守恒")
    gross, fee, funding = (alternative[:, 2:5] - primary[:, 2:5]).sum(0)
    delta = (b - a).sum()
    require(abs(gross - fee - funding - delta) < 1e-6, "触发净额增量有误")
    return [
        changed.sum(),
        gained.sum(),
        lost.sum(),
        slipped.sum(),
        failed.sum(),
        (slipped & gained).sum(),
        delta,
        gross,
        fee,
        funding,
        (b - a)[gained].sum(),
        (b - a)[lost].sum(),
        (b - a)[~gained & ~lost].sum(),
    ]
