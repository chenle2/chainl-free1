from __future__ import annotations

import numpy as np
import pytest

from sim.conflict_accounting import Entry, compare_entries, reconstruct


def test_amount_change_is_not_classified_as_earlier_exit():
    prior = Entry(100, "COIN", -1, 6, 10, 500, 1, 515, 18, 1, 0.5, 16.5)
    next_order = Entry(100, "COIN", -1, 4, 10, 300, 1, 310, 4, 0.5, 0.5, 3)
    lost = Entry(300, "SECOND", 1, 8, 5, 420, 3, 420, -4, 0.2, -0.1, -4.1)
    rows, parts = compare_entries(
        {item.key: item for item in (prior, lost)},
        {next_order.key: next_order},
        {(300, "COIN", -1): 1, lost.key: 2},
        1e-6,
    )
    groups = {r[0]: r[-1] for r in rows}
    assert groups == pytest.approx({"预警提前退出": -8, "数量差额": -5.5, "延续缺席": 4.1})
    assert sum(r[-1] for r in parts) == pytest.approx(3 - (16.5 - 4.1))
    assert parts[0][5] == 4 and parts[1][5] == 2
    with pytest.raises(ValueError):
        compare_entries(
            {prior.key: prior},
            {next_order.key: Entry(100, "COIN", -1, 4, 11, 300, 1, 310, 4, 0.5, 0.5, 3)},
            {},
            1e-6,
        )


def test_multiple_exit_fills_keep_first_trigger():
    from sim.fill_attribution import allocate_fills

    entries = np.zeros((3, 16))
    entries[:, :8] = [
        [900, 0, 2, 10, 0.1, 0, 0, 79.9],
        [4500, 0, -1, 12, 0.06, 2, 1, 81.84],
        [4560, 0, -1, 11, 0.04, 1, 1, 82.8],
    ]
    entries[0, 10:13] = [20, 2, 2]
    entries[0, 13] = 9.4
    account = np.zeros((1, 28))
    account[0, [1, 2, 3, 5, 6]] = [82.8, 3, 0.2, 1, 2]
    assets = [("UNIT", 1.0)]
    history = {900: (10, 0.15)}
    rates = [(3600, 0.0)]

    def symbol(at, j):
        return assets[j]

    def fees(begin, end, j, name):
        return [(t, amt) for t, amt in rates if begin <= t // 3600 <= end]

    def prior(stamp, j, name):
        return history[stamp]

    trades = allocate_fills(
        entries, account, 82.8, symbol, fees, prior, {"初始": 80, "起点": 0, "容差": 1e-6}, 0
    )
    report = reconstruct(entries, trades, symbol, 1e-6)
    episode = report[900, "UNIT", 1]
    assert episode.first_exit == 4500 and episode.end == 4560
    assert episode.net == pytest.approx(2.8)
    entries[-1, 2] = 1
    with pytest.raises(ValueError):
        reconstruct(entries, trades, symbol, 1e-6)
