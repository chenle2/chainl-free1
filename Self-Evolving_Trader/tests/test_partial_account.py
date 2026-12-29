from __future__ import annotations

import numpy as np
import pytest

from sim.conditional_fills import eligible_retry, run_session
from sim.execution_mix import increment, schedule_capacity, switched
from sim.fill_attribution import allocate_fills
from sim.overnight_cash import reconcile
from sim.partial_account import staged


def fixture():
    t = 16 * 3600 + np.arange(24) * 3600
    periods = np.array([[0, 24]])
    lot = np.array([[[1.0], [1.0], [5.0]]])
    hourly = np.zeros((24, 1, 7))
    hourly[:, :, 4] = 0.001
    tape = np.ones((24, 60, 1, 5)) * 10.0
    tape[:, :, :, 1:3] = 2000
    tape[:, :, :, 3:] = 20000
    for minute, volume in zip((15, 16, 17), (300, 400, 300), strict=True):
        tape[0, minute, 0, 2] = volume
        tape[0, minute, 0, 4] = volume * 10
    mark = np.full((24, 60, 1, 4), 10.0)
    orders = np.tile([1, 0], (24, 1))
    allow = np.ones((24, 1))
    terms = np.array(
        [80.0, 2.0, 1.2, 0.25, 0.05, 10.1, 0.06, 0.05, 15, 1, 0.0005, 0.0002, 0.01, 0.0025, 28800]
    )
    return [t, periods, lot, hourly, tape, mark, orders, allow, terms]


def account(data, grace, kind):
    state = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
    daily = np.zeros((1, 28))
    daily[:, 11] = np.inf
    fills = np.zeros((120, 16))
    flag = staged(*data, 0, 24, state, 1, daily, np.array([True]), 2, fills, grace, kind)
    assert flag[0] == 0
    reconcile(daily, 80, 10, True)
    return daily[0], fills[: int(state[7])]


def test_same_ticket_aggregates_quantity_and_protects_the_original_limit():
    setup = fixture()
    base, old = account(setup, 0, 0)
    assert base[23] == 0 and len(old) == 2 and old[0, 2] == 3
    new, orders = account(setup, 3, 1)
    np.testing.assert_array_equal(orders[:, 2], [3, 4, 2, -9])
    assert (new[5], new[23], new[25]) == (1, 2, 0)
    assert new[7] <= 96 and new[24] == pytest.approx((orders[1:3, 2] * orders[1:3, 3]).sum())
    assert (orders[:-1, 12] <= orders[:-1, 11]).all()
    assert np.all(np.diff(orders[:-1, 13]) >= 0) and np.allclose(orders[:-1, 14], 10)
    view = schedule_capacity(setup[4][0, :, 0], 1, setup[2][0, :, 0], 0.001, setup[8], 96.0, 3)
    assert view[5] == 3 and view[7] == 9 and view[8] == pytest.approx(new[7])

    def market_rule(stamp, col):
        return str(col), setup[2][0, 0, col]

    def funding(first, last, col, symbol):
        return [(h * 3600, float(setup[3][h - 16, col, 2])) for h in range(first, last + 1)]

    def quote_at(stamp, col, symbol):
        ref = int((stamp - setup[0][0]) // 60)
        return setup[4].reshape(-1, 1, 5)[ref - 1, col, 0], 0.0

    split = allocate_fills(
        orders,
        new[None, :],
        new[1],
        market_rule,
        funding,
        quote_at,
        {"初始": 80.0, "起点": 16 * 3600, "容差": 1e-6},
        3,
    )
    assert len(split) == 3 and sum(row[-2] for row in split) == pytest.approx(new[13])
    corrupt = orders.copy()
    corrupt[1, 13] -= 0.1
    with pytest.raises(ValueError, match="保护"):
        allocate_fills(
            corrupt,
            new[None, :],
            new[1],
            market_rule,
            funding,
            quote_at,
            {"初始": 80.0, "起点": 16 * 3600, "容差": 1e-6},
            3,
        )


def test_prior_volume_sign_has_no_current_or_future_input():
    data = fixture()
    tape = data[4][0, :, 0]
    tape[:16, 1] = 2_500
    tape[:16, 3] = 25_000
    assert eligible_retry(tape, 16, 1, 0.4, 10.0, 1)
    tape[16:, 2] = 50_000
    tape[16:, 4] = 500_000
    assert eligible_retry(tape, 16, 1, 0.4, 10.0, 1)
    assert not eligible_retry(tape, 17, 1, 0.4, 10.0, 1)
    assert not eligible_retry(tape, 16, -1, 0.4, 10.0, 1)
    assert not eligible_retry(tape, 16, 1, 0.2, 10.0, 4)


def test_conditional_retry_preserves_original_amount_and_time_when_disabled():
    setup = fixture()
    reference, entries = account(setup, 3, 1)
    for gate in (0, 1, 2):
        state = np.array([80.0, 80.0, 0.0, 80.0, 0.0, 80.0, 80.0, 0.0])
        ledger = np.zeros((1, 28))
        ledger[:, 11] = np.inf
        timeline = np.zeros((60, 16))
        plan = np.array([[2, 3, 1, gate, 1.2, 0.25, 10.1, 0.05]])
        counts = np.zeros((1, 2), dtype=np.int64)
        result = run_session(*setup, 0, 24, state, 1, ledger, np.array([True]), plan, timeline, counts)
        assert result[0] == 0
        if gate == 0:
            np.testing.assert_array_equal(ledger[0], reference)
            np.testing.assert_array_equal(timeline[: int(state[7])], entries)
        else:
            assert counts[0, 0] > 0
            assert ledger[0, 24] <= 96.0
            assert (counts[0, 1] == 0) == (gate == 1)


def test_no_repeated_entry_after_protection_or_price_violation():
    setup = fixture()
    setup[4][0, 16:19, 0, 4] *= 1.1
    _, fills = account(setup, 3, 1)
    assert len(fills) == 2 and fills[0, 2] == 3
    setup = fixture()
    setup[5][0, 15, 0] = [10.0, 10.0, 9.20, 10.0]
    _, fills = account(setup, 3, 1)
    assert fills[1, 6] == 2 and fills[1, 0] == fills[0, 0] + 60
    assert not np.any(fills[:, 6] == 5)
    setup = fixture()
    setup[4][0, 15, 0, 4] *= 1.2
    _, skip = account(setup, 3, 1)
    _, later = account(setup, 3, 2)
    assert skip[0, 0] == setup[0][1] + 900
    assert later[0, 0] == setup[0][0] + 960 and later[0, 6] == 6


def test_factor_decomposition_reproduces_interacting_costs():
    settings = fixture()[-1]
    alternative = settings.copy()
    alternative[8:12] = [18, 3, 0.00075, 0.001]
    assert switched(settings, alternative, 1)[8] == 18 and switched(settings, alternative, 2)[10] == 0.00075
    np.testing.assert_array_equal(switched(settings, alternative, 15), alternative)
    records = np.array(
        [float(bool(i & 1)) * 3 + float(bool(i & 2)) * 7 + 10 * int((i & 3) == 3) for i in range(16)]
    )
    np.testing.assert_allclose(increment(records, 4), [8.0, 12.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        increment(records[:-1], 4)
