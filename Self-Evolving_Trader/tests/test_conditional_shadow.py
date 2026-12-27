import time
from copy import deepcopy

import pytest

from microstructure.watch import atomic_json
from sim.conditional_study import lock, register, validate_experiment
from sim.paper import new_account
from sim.group_ledger import frozen
from sim.regime_observation import digest


def fixtures(directory, boundary):
    names = [f"COIN{j}USDT" for j in range(20)]
    rule = dict(style="fade", threshold=15, net_bps=5, min_move=0.035, maker_bps=2.0, trigger="breadth")
    sizing = dict(turn=24, threshold=0.55)
    terms = dict(spread=4.0, slippage=1.0, commission=5.0)
    spec = dict(kind="ensemble", symbols=names)
    model = dict(spec=spec, scenario=dict(costs=terms, notional=500.0), continuation=rule, sizing=sizing)
    base = directory / "hour-v7"
    frozen(base / "model.json", model)
    state = new_account(model, digest(base / "model.json"), boundary - 3600)
    state.pop("capital")
    state["next"] = boundary
    state["mark"] = dict(time=boundary - 3600)
    state["references"] = dict.fromkeys(names, 100.0)
    state["pending"] = dict(
        boundary=boundary,
        issued=int(time.time()),
        input_end=boundary - 3600,
        conditional=dict(rule=rule, side=dict.fromkeys(names, -1)),
        take_profit=None,
        due=[],
        allocation=dict(weights=dict.fromkeys(names, 0.0), due=False, restore=False, threshold=0.55),
    )
    atomic_json(base / "paper.json", state)
    return names


def event(t, symbols, price):
    entries = {}
    books = {}
    prices = {}
    for name in symbols:
        book = dict(E=t * 1000 + 3000, asks=[[price + 0.01, 100]], bids=[[price - 0.01, 100]])
        entries[name] = dict(
            time=t * 1000 + 3500,
            boundary=t,
            symbol=name,
            book=book,
            rules=dict(step=0.01, tick=0.01, minimum=0.01, notional=5.0),
        )
        books[name] = dict(book, E=t * 1000 - 2000, received=t * 1000 - 1900)
        prices[name] = [price, price - 0.01, price + 0.01, 100, 100, t * 1000 - 1000]
    return dict(boundary=t, last=prices, books=books, entry=dict(entries=entries), funding=[], minute=[])


@pytest.mark.parametrize("triggered", [False, True])
def test_identical_positions_and_explicit_trigger_only(tmp_path, triggered):
    start = int(time.time()) // 3600 * 3600 + 3600
    end = start + 3600
    symbols = fixtures(tmp_path, start)
    trial = tmp_path / "paired"
    assert register(tmp_path, trial, start, end)["capital"] == 10000.0
    locked = lock(tmp_path, trial, start)
    assert locked["issued_ms"] < start * 1000
    before = event(start, symbols, 105.0 if triggered else 101.0)
    final = event(end, symbols, 100.0)
    final["entry"] = None
    frame = deepcopy(final["last"])
    for item in frame.values():
        item[-1] = (start + 3590) * 1000
    final["minute"] = [dict(asof_ms=(start + 3591) * 1000, quotes=frame)]
    frozen(trial / "tapes" / f"{start}.json", before)
    frozen(trial / "tapes" / f"{end}.json", final)
    check = validate_experiment(trial, end)
    assert check["complete"] and check["hours"] == 1
    assert check["arms"][1]["orders"] == 0
    assert check["arms"][0]["orders"] == (40 if triggered else 0)
    assert bool(check["triggers"]) == triggered
    assert (check["edge"] < 0) == triggered
    assert check == validate_experiment(trial, end)
    frozen_plan = trial / "plans" / f"{start}.json"
    atomic_json(frozen_plan, dict(locked, issued_ms=start * 1000))
    with pytest.raises(ValueError):
        validate_experiment(trial, end)
