from dataclasses import replace
import hashlib

import numpy as np
import pytest

from microstructure.watch import atomic_json
from sim.basket import Panel, timestamp
from sim.engine import ExecutionCosts
from sim.group_ledger import read
from sim.loss_attribution import equal_move, signed_parts
from sim.loss_diagnostics import update
from sim.market_state import describe, recent_observations, signals
from sim.net_rate import from_frame
from sim.regime_evaluation import protocol, validate_folder
from sim.regime_learning import evidence, fit
from sim.regime_policy import INDEX, RULES, transform
from sim.regime_replay import Experiment, load_sample, save_sample
from sim.regime_report import report
from sim.strategy_replay import DIRECT, PRICE, HourlyMarket, Strategy
from sim.validate_accounts import TradingMonth


PARAMETERS = {
    "learning": {
        "months": 18,
        "minimum_months": 4,
        "embargo": 24,
        "ridge": 1.5,
        "minimum_blocks": 8,
        "scale": 75,
        "penalty": 0.75,
        "minimum_days": 12,
        "coefficient": 0.35,
        "decay_days": 140,
        "stress_weight": 0.2,
        "lag_weight": 0.2,
    },
    "acceptance": {
        "minimum_months": 6,
        "majority": 0.55,
        "drawdown_delta": 0.02,
        "lower_bound": 0,
        "maximum_share": 0.5,
        "live_hours": 168,
        "revert_drawdown": 0.03,
        "revert_rate": 0,
    },
    "switching_cost": 5,
    "horizon": 6,
}


def market(start, n):
    rng = np.random.default_rng(start)
    symbols = ("BTCUSDT", *(f"COIN{j}USDT" for j in range(19)))
    grid = np.arange(n, dtype=int)
    change = rng.normal(0.0, 0.004, (n, 20)) + 0.0008 * np.cos(grid[:, None] / 19)
    close = np.exp(np.cumsum(change, axis=0)) * 100.0
    opening = np.vstack([np.full((1, 20), 100.0), close[:-1]])
    volume = rng.uniform(1.0e5, 5.0e5, close.shape)
    carry = np.zeros_like(close)
    carry[::8] = close[::8] * 0.0001
    p = Panel(
        symbols,
        start + (grid - 960) * 3600,
        3600,
        opening,
        np.maximum(opening, close) * 1.01,
        np.minimum(opening, close) * 0.99,
        close,
        volume,
        rng.uniform(0.25, 0.75, close.shape) * volume,
        carry,
        np.full(20, 0.01),
    )
    rule = dict(step=0.001, minimum=0.001, notional=5.0)
    view = from_frame(p, dict.fromkeys(symbols, rule))
    watch = rng.normal(0.0, 0.12, (*close.shape, 6))
    aux = recent_observations(opening, watch, p)
    return view, watch, aux


def experiment(start):
    view, watch, added = market(start, 960 + 24 * 28)
    rule = dict(factor="position_over_accounts", stride=6, preference=0.25)
    model = dict(spec=dict(members=[rule]), lag_hours=1, capital=10000.0, threshold=0.005, reinvest=False)
    key = "participation.paired"
    profile = Strategy(key, "model-v1", DIRECT, start, 3, model, 5, ExecutionCosts(4.0, 1.0, 5.0), 10000.0)
    mo = TradingMonth(start, start + 24 * 28 * 3600, view, 960, {key: model}, {}, None, {}, {}, {}, {})
    return Experiment(profile, mo, signals(view.panel, added), watch, ExecutionCosts(10.0, 3.0, 5.0))


def test_replay_fits_only_prior_data_and_recomputes_each_portfolio(tmp_path):
    plan = protocol(PARAMETERS)
    old = []
    origin = timestamp("2023-01-01")
    hashes = {}
    stage = tmp_path / "walk"
    for step in range(7):
        start = origin + step * 28 * 86400
        trial = experiment(start)
        block = trial.alternatives()
        assert block.reward.shape == (3, 112, len(RULES))
        assert np.all(block.known == block.clock - 3600)
        assert np.all(block.stats[:, INDEX["pause"], 0] == 0.0)
        assert np.all(block.stats[:, 0, 2] > 0)
        save_sample(tmp_path, block)
        sample = load_sample(tmp_path / (block.key + ".npz"))
        if step >= 4:
            location = stage / str(step)
            results = validate_folder(location, trial, old, sample, plan)
            assert results["through"] <= start - 24 * 3600
            assert results["pnl"].shape == (3, 4, 672)
            np.testing.assert_array_equal(results["pnl"][:, 0], sample.reference)
            assert np.unique(results["chosen"][1]).size == 1
            output = location / (block.key + ".npz")
            hashes[str(output.relative_to(stage))] = hashlib.sha256(output.read_bytes()).hexdigest()
        old.append(sample)
    atomic_json(
        stage / "definition.json",
        dict(parameters=PARAMETERS, signature=plan.signature(), versions={block.key: block.version}),
    )
    atomic_json(stage / "hashes.json", hashes)
    report(stage, tmp_path / "report", 200, 197)
    summary = read(tmp_path / "report" / "index.json")["accounts"][0]
    assert summary["end"] == block.end and not summary["passed"]
    for result in summary["comparisons"]:
        assert result["increment"] == pytest.approx(
            result["loss_reduction"] - result["forgone"] + result["idle_contribution"]
        )
    with pytest.raises(ValueError):
        fit(old, block.start, plan.learning)
    future = replace(block, reward=block.reward.copy())
    future.reward[:, -1] += 1.0e6
    np.testing.assert_array_equal(
        evidence(old, block.end, plan.learning).y, evidence(old[:-1] + [future], block.end, plan.learning).y
    )
    output.write_bytes(b"changed")
    with pytest.raises(ValueError):
        report(stage, tmp_path / "report", 200, 197)


def test_causal_features_and_incomplete_external_feed():
    view, watch, extra = market(timestamp("2026-01-01"), 1420)
    p = view.panel
    partial = p.cut(int(p.time[0]), int(p.time[1250]))
    context = signals(p, extra)
    truncated = signals(partial, extra[:1250])
    np.testing.assert_allclose(context.matrix[:1250], truncated.matrix, atol=1.0e-10)
    assert describe(context, 1249)["asof"] == p.time[1250]
    assert describe(context, 1249)["external"] == 4
    w = np.zeros_like(p.close[-24:])
    w[:, :4] = -0.25
    slots = np.arange(len(p.time) - 24, len(p.time))
    choices = transform(w, context, slots, 0.25)
    np.testing.assert_array_equal(choices[0], w)
    assert np.max(abs(choices).sum(2)) <= 1.000001
    assert np.max(abs(choices[INDEX["direction"]].sum(1))) < 0.41
    extra[:, 0:5] = np.nan
    unavailable = signals(p, extra)
    assert describe(unavailable, 1249)["interest"] is None
    changed = transform(w, unavailable, slots, 0.25)
    for i, item in enumerate(RULES):
        if item.external:
            np.testing.assert_array_equal(changed[i], w)
    with pytest.raises(ValueError):
        transform(w, context, slots[::-1], 0.25)
    with pytest.raises(ValueError):
        signals(p, watch)


def test_legacy_execution_pairs_use_separate_prices():
    view, watch, added = market(timestamp("2026-01-01"), 1248)
    p = view.panel
    spec = dict(
        kind="rule",
        key="m6",
        common_weight=0.5,
        threshold=0.25,
        direction=1,
        seconds=3600,
        symbols=list(p.symbols),
    )
    profile = Strategy(
        "hour",
        "fixed",
        PRICE,
        int(p.time[960]),
        0,
        dict(spec=spec),
        0,
        ExecutionCosts(4.0, 1.0, 5.0),
        10000.0,
    )
    cache = dict(
        hi=p.high[960:], lo=p.low[960:], minute=p.open[960:] * 1.002, late=p.close[960:], wide=p.close[960:]
    )
    m = HourlyMarket(view, signals(p, added), cache, 960, len(p.time))
    trial = Experiment(profile, m, m.context, watch, ExecutionCosts(10.0, 3.0, 5.0))
    sample = trial.alternatives()
    assert sample.delay.shape[0] == 3
    np.testing.assert_array_equal(sample.delay[0], sample.stats[0, 0])
    assert np.ptp(sample.delay[:, 0]) > 0
    assert sample.stats[1, 0, 2] > sample.stats[0, 0, 2]
    np.testing.assert_array_equal(sample.reward[0, :, INDEX["pause"]], 0.0)


def test_accounting_is_fixed_when_evidence_changes():
    names = ["A", "B", "C", "D"]
    first = dict.fromkeys(names, 100.0)
    moved = equal_move(
        names, dict(zip(names, [-1.0, -3.0, 0.0, 0.0])), first, dict(zip(names, [99.0, 110.0, 98.0, 94.0]))
    )
    components = signed_parts(moved, 1.0, 2.0, 0.0, 0.1, -0.1, None)
    assert sum(n for n in components.values() if n is not None) == pytest.approx(-32.0)
    record = dict(
        start=0,
        end=3600,
        driver="direction",
        net=-32.0,
        direction_grade="等待到期",
        cost_flip=False,
        skipped=False,
        combined=False,
    )
    registry = {}
    assert update(registry, "name", "hash", record, 3600) == 1
    assert update(registry, "name", "hash", record, 7200) == 1
    assert update(registry, "name", "hash", dict(record, direction_grade="相反"), 21600) == 2
    with pytest.raises(ValueError):
        update(registry, "name", "hash", dict(record, net=8.0), 25200)
