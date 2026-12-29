from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from sim import cards
from sim import engine as e
from sim.entry_memory import ACTIONS
from sim.evaluate import evaluation_context
from sim.limit_experience import card_index


class Pullback:
    def plan(self, frame):
        return e.ZonePlan("震荡区间", 101, 99)

    def decide(self, frame, state):
        if len(frame) == 2:
            return e.BarDecision(
                "place_limit",
                "buy",
                100,
                99,
                101,
                101,
                market_context={"source": "exchange", "symbol": "SAMPLE", "interval": "15m"},
            )
        if state.pending:
            return e.BarDecision("cancel")
        return e.BarDecision("hold")


def example(start, outcome):
    path = [(100.8, 101.05, 100.5, 100.8)] * 2
    path.append((100.5, 100.6, 100.01, 100.1))
    if outcome == "gain":
        path.extend(
            [(100.3, 101.1, 100.1, 100.9), (100.9, 101.02, 100.2, 100.91), (100.9, 101.1, 100.3, 100.81)]
        )
    else:
        path.extend([(100.1, 100.2, 98.92, 99.1), (99.1, 99.5, 99.0, 99.1), (99.1, 99.4, 98.9, 99.15)])
    frame = pd.DataFrame(path, columns=["open", "high", "low", "close"])
    frame["time"] = start + frame.index * 900
    frame["atr"] = 1.0
    context = evaluation_context(frame)
    runner = e.EpisodeRunner(
        Pullback(), str(start), use_ticks=False, context=context, costs=e.ExecutionCosts(0, 0, 0)
    )
    runner.begin(frame, 0)
    for j in range(1, len(frame)):
        if runner.feed(frame, j):
            break
    runner.finish_data_end()
    actual = runner.ep
    assert actual.net_R is None
    items = cards.extract_cards_from_episode(asdict(actual), frame, context=context)
    entry = next(v for v in items if v["decision"]["action"] == "place_limit")
    return entry, context


def test_unfilled_order_and_next_independent_support_then_dispute():
    first, ctx = example(86400, "gain")
    second, _ = example(2 * 86400, "gain")
    third, _ = example(3 * 86400, "loss")
    shadow = first["counterfactual"]["entryReview"]
    assert set(shadow["paths"]) == set(ACTIONS)
    assert shadow["complete"] and shadow["accountCredit"] == 0 and not shadow["paths"]["原价"]["filled"]
    assert shadow["paths"]["调整一档"]["net"] > 0.5 and shadow["paths"]["调整两档"]["net"] > 0.5
    query = {**first["market_context"], "cost_bps": first["cost_bps"]}
    assert not card_index([first], query, 2 * 86400)
    assert not card_index([first, second], query, 2 * 86400)
    hints = card_index([first, second], query, 3 * 86400)
    assert len(hints) == 1
    message = cards.render_cards(list(hints.values()), ctx)
    assert "支持 1 次" in message and "对照收益不计入账户" in message
    assert not card_index([first, second, third], query, 4 * 86400)
    assert not card_index([first, second], {**query, "interval": "5m"}, 4 * 86400)
