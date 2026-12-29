from __future__ import annotations

import numpy as np
import pytest

from sim.monthly_policies import choose, policy_book


def test_monthly_policy_requires_complete_mature_history_and_rejects_one_off_days():
    returns = np.zeros((4, 8, 361))
    returns[1, :, 0] = 200
    returns[2, :, :180] = 0.01
    returns[3, :, :180] = 1
    returns[3, 7, :180] = -1
    assert choose(returns, 180, 180, 1, 3) == (0, None)
    pick, scores = choose(returns, 181, 180, 1, 3)
    assert pick == 2 and scores[1] == 0 and scores[2] == pytest.approx(1.79)
    assert choose(returns, 181, 180, 1, 4)[0] == 1
    returns[0, :, 180:] = 10000
    assert choose(returns, 181, 180, 1, 3)[0] == 2
    assert choose(returns, 182, 180, 1, 3)[0] == 0
    choices, logs = policy_book(returns, [0, 180, 181, 182], 180, 1, 3)
    assert choices.tolist() == [0, 0, 2, 0]
    assert logs[2][1:3] == [0, 180]


def test_mature_windows_ignore_future_missing_data():
    paths = np.ones((4, 8, 200))
    paths[1, :, :90] = 2
    paths[2, :, 90:] = np.nan
    assert choose(paths, 91, 90, 1, 3)[0] == 1
    with pytest.raises(ValueError, match="历史持仓"):
        choose(paths, 92, 90, 1, 3)
