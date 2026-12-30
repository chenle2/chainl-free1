from __future__ import annotations

import numpy as np
import pytest

from sim.market_append import append_funding, append_market


def test_hour_overlap_retained_once_including_buyer_seller_volume(tmp_path):
    symbols = np.array(["AAA", "BBB"])
    tape = np.ones((180, 2, 8))
    tape[:, :, 3] = 10.0
    tape[:, 1, 6] = np.arange(len(tape))
    mark = np.full((180, 2, 4), 10.0)
    times = np.arange(180) * 60
    path = tmp_path / "prices.npz"
    np.savez(path, names=symbols, time=times[:120], tape=tape[:120], mark=mark[:120])
    with np.load(path, allow_pickle=False) as old:
        stamps, merged, basis, dp, dm = append_market(
            old, times[60:], tape[60:], mark[60:], symbols, 3600, 7200, 10800, 1e-8
        )
        np.testing.assert_array_equal(stamps, times)
        np.testing.assert_array_equal(merged, tape)
        np.testing.assert_array_equal(basis, mark)
        assert not dp.any() and not dm.any()
        tape[61, 1, 6] += 0.05
        with pytest.raises(AssertionError):
            append_market(old, times[60:], tape[60:], mark[60:], symbols, 3600, 7200, 10800, 1e-8)
        mark[-1, 0, 2] = np.nan
        with pytest.raises(ValueError, match="标记行情"):
            append_market(old, times[60:], tape[60:], mark[60:], symbols, 3600, 7200, 10800, 1e-8)


def test_funding_payment_at_boundary_not_double_counted():
    a = ("XYZ", 3_600_001, 0.001, 100.0)
    b = ("XYZ", 7_200_001, -0.01, 101.0)
    assert append_funding([a], [a, b], ["XYZ"], 3600, 7200, 10800) == [a, b]
    with pytest.raises(ValueError, match="重叠"):
        append_funding([a], [b], ["XYZ"], 3600, 7200, 10800)
    with pytest.raises(ValueError, match="重复"):
        append_funding([a], [a, b, b], ["XYZ"], 3600, 7200, 10800)
