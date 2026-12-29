from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from sim import paper
from sim.breadth import breadth, decisions, holdings
from sim.entry_review import HOUR, RULES, compare, performance, review


def wallet():
    costs = {"commission": 5.0, "spread": 1.0, "slippage": 1.0}
    account = paper.new_account({"spec": {"symbols": ["A", "B"]}, "scenario": {"costs": costs}}, "one", 0)
    actions = {0: ("A", 1), 3: ("B", -1), 5: ("B", 0), 6: ("B", 1)}
    for k in range(8):
        t = k * HOUR
        quotes = {"A": (t, 100 + k, 100.01 + k), "B": (t, 20 + 2 * k, 20.01 + 2 * k)}
        paper.record_hour(account, t, quotes)
        if k == 7:
            break
        amounts = paper.charge(account, [("B", t * 1000, 0.001, 20 + 2 * k)]) if k == 4 else {}
        account["charges"].append({"time": t, "amounts": amounts})
        account["forecasts"].append(
            {"boundary": t, "issued": t - 2, "input_end": t - 60, "side": {"A": 1, "B": -1}}
        )
        if k in actions:
            symbol, size = actions[k]
            book = {"bids": [[quotes[symbol][1], 10]], "asks": [[quotes[symbol][2], 10]]}
            fill = paper.book_fill(
                account["positions"][symbol], symbol, size, size, book, costs, t * 1000 + 23
            )
            account["trades"].append(fill)
    return account


def test_skip_new_position_until_flat_with_funding_and_retained_inventory():
    account = wallet()
    original = deepcopy(account)
    base, slices = review(account, 3 * HOUR, 7 * HOUR, 8 * HOUR)
    path, dropped = compare(base, slices, RULES[1])
    assert [s.start for s in dropped] == [3 * HOUR, 4 * HOUR, 5 * HOUR]
    assert sum(s.funding for s in dropped) < 0
    assert sum(s.executions for s in dropped) == 2
    assert all(s.asset == "B" for s in dropped)
    assert dropped[0].entry.recent == pytest.approx(sum(account["hours"][1]["pnl"].values()))
    for t, v in path.items():
        expected = account["hours"][t // HOUR]["pnl"]
        assert v == pytest.approx(expected["A"] if t < 6 * HOUR else sum(expected.values()))
    assert compare(base, slices, RULES[0])[0] == pytest.approx(base)
    assert performance(list(path.values()), 10000)["rate"] == pytest.approx(sum(path.values()) / 4)
    assert account == original


def test_late_evidence_and_incomplete_ledger():
    a = wallet()
    a["hours"][1]["observed"] = 3 * HOUR + 1
    base, slices = review(a, 3 * HOUR, 6 * HOUR, 8 * HOUR)
    assert not compare(base, slices, RULES[1])[1]
    a["forecasts"][3]["issued"] += 3
    base, slices = review(a, 3 * HOUR, 6 * HOUR, 8 * HOUR)
    assert not compare(base, slices, RULES[4])[1]
    a["hours"][4]["pnl"]["B"] += 0.01
    with pytest.raises(ValueError, match="已实现损益"):
        review(a, 3 * HOUR, 6 * HOUR, 8 * HOUR)
    with pytest.raises(ValueError, match="复核区间"):
        review(a, 3 * HOUR, 6 * HOUR, 5 * HOUR)
    del a["hours"][2]
    with pytest.raises(ValueError, match="完整持仓路径"):
        review(a, 3 * HOUR, 6 * HOUR, 8 * HOUR)


def test_open_position_continues_and_future_close_is_excluded():
    a = wallet()
    prior, items = review(a, 3 * HOUR, 5 * HOUR, 5 * HOUR)
    changed, z = compare(prior, items, RULES[4])
    assert len(z) == 2 and z[-1].position == -1
    b = deepcopy(a)
    b["hours"] = b["hours"][:5]
    b["trades"] = b["trades"][:2]
    assert review(b, 3 * HOUR, 5 * HOUR, 5 * HOUR) == (prior, items)
    assert sum(changed.values()) - sum(prior.values()) == pytest.approx(-sum(i.net for i in z))


def test_breadth_uses_previous_hour_and_resets_each_month():
    prices = np.ones((10, 20))
    prices[1, :14] = 1.1
    amounts = np.ones((10, 20, 2))
    amounts[1, :, 1] = 2
    partitions = [(0, 5), (5, 10)]
    prices[6, :5] = np.nan
    market = breadth(prices, amounts, partitions, 1, 0.7, 16)
    assert not market.ready[[0, 1, 5, 6, 7, 8]].any()
    assert market.rising[2, 0] and market.flow[2, 0] == 1 and market.falling[3, 0]
    times = np.arange(10) * HOUR + 900
    trades = np.array(
        [
            [900, 0, 0, -2, 10],
            [times[3], 0, 1, 1, 11],
            [times[4], 0, 1, 1, 12],
            [times[4], 0, 0, -2, 11],
        ]
    )
    marks = np.full((10, 20), 10.1)
    ref = holdings(times, marks, trades)
    assert list(ref.segment[:6, 0]) == [0, 1, 1, 1, 1, 2]
    observed = decisions(market, ref, 1)
    assert np.flatnonzero(observed[:, 0]).tolist() == [2, 3, 4]
    prices[2:] = 0.2
    amounts[2:] = 0
    changed = breadth(prices, amounts, partitions, 1, 0.7, 16)
    assert np.array_equal(decisions(changed, ref, 1)[:3], observed[:3])
    assert not decisions(changed, ref, 5)[3:].any()
