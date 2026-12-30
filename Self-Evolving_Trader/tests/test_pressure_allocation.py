from __future__ import annotations

import numpy as np
import pytest

from sim.pressure_allocation import scale_plans, size_breaches

SPEC = {
    "调节": list(range(10)),
    "参考": [30, 90],
    "隔离": 1,
    "前期天数": 120,
    "常规倍数": 1.2,
    "缩小": 0.9,
    "放大": 1.5,
    "杠杆": 2,
}


@pytest.mark.parametrize(
    "old,new,phase,opening,sizes",
    [
        (1, -1, 1, True, [1.2, 0.9, 0.9, 1.2, 0.9, 1.2, 0.9, 1.5]),
        (-1, 1, 2, True, [1.2, 0.9, 1.2, 0.9, 0.9, 1.2, 0.9, 1.5]),
        (1, 1, 3, True, [1.2, 0.9, 1.2, 1.2, 1.2, 1.5, 1.5, 1.5]),
        (0, 0, 4, False, [1.2, 0.9, 1.2, 1.2, 1.2, 1.2, 1.2, 1.5]),
    ],
)
def test_previous_pressure_results_set_next_order_ceiling(old, new, phase, opening, sizes):
    values = np.full(185, 1000.0)
    values[29:89] = old
    values[89:119] = new
    valid = np.ones(len(values), dtype=bool)
    measures, labels, allowed, plans = scale_plans(values, valid, SPEC)
    np.testing.assert_array_equal(measures[0], [30 * new, 60 * old + 30 * new])
    assert labels[0] == phase and allowed[0] == opening
    np.testing.assert_array_equal(plans[:8, 0], sizes)
    np.testing.assert_array_equal(plans[8, 7:], plans[2, :-7])
    np.testing.assert_array_equal(plans[9, 30:], plans[2, :-30])
    for i in [1, 9, 34]:
        prefix = scale_plans(values[: 120 + i], valid[: 120 + i], SPEC)
        np.testing.assert_array_equal(prefix[-1], plans[:, :i])
    valid[80] = False
    values[80] = np.nan
    _, labels, allowed, plans = scale_plans(values, valid, SPEC)
    assert labels[0] == 0 and allowed[0] and plans[2, 0] == 1.2


def test_reinvestment_only_from_settled_cash_distinguishes_carry_from_new_orders():
    ledger = np.zeros((3, 28))
    ledger[:, 0] = [80, 120, 60]
    ledger[:, 1] = [120, 60, 75]
    ledger[:, 10] = [96, 81, 72]
    ledger[:, 21] = [0, 96, 60]
    limits = np.array([1.2, 0.9, 1.2])
    assert size_breaches(ledger, limits, 80, 0.25) == (1, 15.0)
    ledger[1, 10] += 0.01
    with pytest.raises(ValueError, match="新增下单"):
        size_breaches(ledger, limits, 80, 0.25)
