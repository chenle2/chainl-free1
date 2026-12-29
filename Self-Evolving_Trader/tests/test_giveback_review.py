from __future__ import annotations

import numpy as np
import pytest

from sim.giveback_review import Evidence, History, cross_section, guard_actions


def test_maturity_and_nonoverlapping_loss_evidence():
    cfg = {"停用差": 3, "正例差": 2, "样本": 3, "最低基点": 10.0}
    pool = History()
    assert pool.admit(Evidence(0, 10, 11, 30.0, "a"))
    assert not pool.admit(Evidence(5, 16, 20, -50.0, "b"))
    for i in (2, 3):
        assert pool.admit(Evidence(i * 10, i * 10 + 5, i * 10 + 6, 40.0, str(i)))
    assert pool.status(cfg)[0] == "候选"
    for i in range(4, 10):
        pool.admit(Evidence(i * 10, i * 10 + 5, i * 10 + 6, -25.0, str(i)))
    assert pool.status(cfg)[0] == "暂停"
    with pytest.raises(ValueError):
        pool.admit(Evidence(151, 160, 159, 4.0, "future"))


def test_post_trigger_minutes_cannot_change_warning():
    tape = np.ones((3, 60, 12, 5))
    tape[1, :10, :, 0] = 0.95
    tape[1, 9, 0, 0] = 0.90
    tape[1, :10, 0, 3] = 2.0
    market = {"tape": tape, "symbols": np.tile(np.arange(12), (3, 1))}
    now = cross_section(market, 1, 9, 0, 1, 15, 12)
    assert guard_actions(now, None)[2] and not guard_actions(now, None)[8]
    tape[1, 10:] *= 100.0
    assert now == cross_section(market, 1, 9, 0, 1, 15, 12)
