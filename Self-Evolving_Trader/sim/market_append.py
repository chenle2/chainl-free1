from __future__ import annotations

import numpy as np

from .feedback import require


def append_market(previous, times, tape, mark, names, overlap, cutoff, stop, tolerance):
    require(
        overlap < cutoff < stop and cutoff - overlap == 3600 and (stop - cutoff) % 3600 == 0, "重叠区间有误"
    )
    expected = np.arange(overlap, stop, 60)
    prior = previous["time"]
    np.testing.assert_array_equal(np.asarray(names), previous["names"])
    np.testing.assert_array_equal(times, expected)
    np.testing.assert_array_equal(prior, np.arange(prior[0], cutoff, 60))
    original = previous["tape"]
    earlier = previous["mark"]
    require(
        len(names) == len(set(names)) > 0
        and original.shape == (len(prior), len(names), 8)
        and tape.shape == (len(expected), len(names), 8)
        and earlier.shape == (len(prior), len(names), 4)
        and mark.shape == (len(expected), len(names), 4),
        "名单或行情宽度异常",
    )
    require(
        np.isfinite(tape).all()
        and np.isfinite(mark).all()
        and (mark > 0).all()
        and (tape[:, :, 3] > 0).all(),
        "成交或标记行情缺失",
    )
    np.testing.assert_allclose(original[-60:], tape[:60], atol=tolerance, rtol=1e-10)
    np.testing.assert_allclose(earlier[-60:], mark[:60], atol=tolerance, rtol=1e-10)
    trades = np.max(abs(original[-60:] - tape[:60]), axis=(0, 2))
    marks = np.max(abs(earlier[-60:] - mark[:60]), axis=(0, 2))
    merged = np.concatenate([prior, times[60:]])
    require(merged[-1] + 60 == stop and np.all(np.diff(merged) == 60), "时间存在缺失或重复")
    return merged, np.concatenate([original, tape[60:]]), np.concatenate([earlier, mark[60:]]), trades, marks


def append_funding(before, after, names, overlap, cutoff, stop):
    old = {(s, ms): (rate, mark) for s, ms, rate, mark in before}
    current = {(s, ms): (rate, mark) for s, ms, rate, mark in after}
    require(len(old) == len(before) and len(current) == len(after), "资金费重复")
    require(
        all(s in names and t < cutoff * 1000 for s, t in old)
        and all(s in names and overlap * 1000 <= t < stop * 1000 for s, t in current),
        "资金费范围错误",
    )
    require(
        {k: v for k, v in old.items() if k[1] >= overlap * 1000}
        == {k: v for k, v in current.items() if k[1] < cutoff * 1000},
        "重叠资金费不一致",
    )
    rates = [(s, t, r, m) for (s, t), (r, m) in (old | current).items()]
    require(
        all(
            np.isfinite(rate) and np.isfinite(mark) and (mark > 0 or rate == 0) for _, _, rate, mark in rates
        ),
        "资金费资料无效",
    )
    return sorted(rates, key=lambda r: (r[0], r[1]))
