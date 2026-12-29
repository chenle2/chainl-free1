from __future__ import annotations

import numpy as np

from sim.holding_band import keep, proposes, tenure


def test_holding_threshold_does_not_grant_permission_to_reopen_or_displace():
    signals = np.array(
        [[-0.24, 0, 0], [-0.18, 0.25, 0], [-0.16, 0.25, 0], [-0.16, 0.24, -0.23], [-0.17, 0, 0]]
    )
    selected = np.where(abs(signals) >= 0.22, np.sign(signals), 0.0)
    periods = [(0, 4), (4, 5)]
    extra = proposes(signals, selected, np.full((2, 3), 5.0), periods, 0.15, 23.52)
    elapsed = tenure(selected, extra, periods)
    assert list(elapsed[:, 0]) == [0, 1, 2, 3, 0]
    change, scale, retained = keep(
        signals, np.ones_like(signals), selected, extra, elapsed, 3, np.argsort(-abs(signals), axis=1)
    )
    assert list(retained[:, 0]) == [False, True, True, False, False]
    assert (scale[retained] == 0.0).all()
    assert (change[retained] * signals[retained] > 0).all()
    np.testing.assert_array_equal(signals[selected != 0], change[selected != 0])


def test_reversal_and_sign_loss_stop_grace_period():
    targets = np.array([[1.0], [0], [0], [0], [-1], [0], [0]])
    adjacent = np.array([[0.0], [0.2], [-0.20], [0], [0], [-0.22], [-0.23]])
    ages = tenure(targets, adjacent, [(0, 7)])
    assert list(ages[:, 0]) == [0, 1, 0, 0, 0, 1, 2]
    _, scale, kept = keep(
        np.where(targets != 0, targets, adjacent),
        np.ones_like(targets),
        targets,
        adjacent,
        ages,
        1,
        np.zeros_like(targets, dtype=int),
    )
    assert kept.sum() == 2 and (scale[kept] == 0).all()
