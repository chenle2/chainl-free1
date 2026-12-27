from dataclasses import replace
import numpy as np
import pytest
from microstructure.watch import atomic_json
from sim.basket import utc
from sim.group_ledger import cohorts, initialize, commit, verify, read
from sim.position_overlay import PositionInputs, WeightPolicy, allocate

PARAMETERS = WeightPolicy(6, 0.5, 0.25, 0.5, 3.0, 6, 24, 0.12, 0.20, 0.5)


def market():
    n = 120
    rng = np.random.default_rng(73567)
    data = np.exp(np.cumsum(rng.normal(0, 0.003, (n + 720, 8)), axis=0)) * 100.0
    data[-1, 0] *= 1.35
    ticks = np.arange(len(data)) * 3600
    values = np.repeat(np.array([[0.14, 0.19, 0.10, -0.21, -0.06, -0.11, 0.0, -0.06]]), n, axis=0)
    values[: n // 2, 4] = 0.0
    observed = rng.normal(0, 0.1, (3, n, 8))
    return PositionInputs(ticks[720:] + 7200, values, ticks, data, np.ones_like(data, dtype=bool), *observed)


def test_overlay_replays_shortened_market_and_excludes_future():
    data = market()
    actual = allocate(data, PARAMETERS)
    for n in (1, 6, 61, 99, len(data.original)):
        cut = PositionInputs(
            data.decision[:n],
            data.original[:n],
            data.candles[: 720 + n],
            data.closes[: 720 + n],
            data.live[: 720 + n],
            data.position_log_ratio[:n],
            data.leader_log_ratio[:n],
            data.market_log_ratio[:n],
        )
        short = allocate(cut, PARAMETERS)
        for label in ("original", "trend", "reduced", "positioning"):
            np.testing.assert_allclose(
                getattr(actual, label)[:n], getattr(short, label), rtol=0.0, atol=1.0e-11
            )


def test_overlay_reserves_funds_after_a_jump():
    data = market()
    result = allocate(data, PARAMETERS)
    assert result.overheated[-1, 0]
    assert result.reduced[-1, 0] == pytest.approx(0.5 * result.trend[-1, 0])
    for positions in (result.trend, result.reduced, result.positioning):
        assert np.all(positions[data.original == 0.0] == 0.0)
        assert (positions * data.original >= 0).all()
        assert abs(positions).max() <= 0.25 + 1.0e-11
        assert np.all(abs(positions).sum(1) <= abs(data.original).sum(1) + 1.0e-9)
    only = data.original.copy()
    only[:, 1:] = 0.0
    thin = allocate(replace(data, original=only), PARAMETERS)
    assert thin.reduced[-1].sum() == pytest.approx(0.07)
    assert (thin.reduced[:, 1:] == 0).all()


def test_overlay_ignores_missing_readings_and_handles_flat_book():
    data = market()
    missing = np.full_like(data.original, np.nan)
    none = replace(data, market_log_ratio=missing, leader_log_ratio=missing, position_log_ratio=missing)
    result = allocate(none, PARAMETERS)
    assert np.isfinite(result.reduced).all() and not result.participation.any()
    zero = allocate(replace(none, original=np.zeros_like(none.original)), PARAMETERS)
    assert not any(np.any(x) for x in [zero.trend, zero.reduced, zero.positioning])


def test_overlay_rejects_inconsistent_time_missing_prices_and_overexposure():
    data = market()
    for item in (
        replace(data, candles=data.candles + 3600),
        replace(data, decision=data.decision[::-1]),
        replace(data, leader_log_ratio=data.leader_log_ratio[:-1]),
        replace(data, original=data.original * 3),
        replace(data, closes=np.zeros_like(data.closes)),
    ):
        with pytest.raises(ValueError):
            allocate(item, PARAMETERS)
    with pytest.raises(ValueError):
        allocate(data, replace(PARAMETERS, asset_limit=0.5))


def test_overlay_books_costs_and_reconciles_all_accounts(tmp_path):
    sample = market()
    signals = allocate(sample, PARAMETERS)
    groups = {
        "original": signals.original,
        "trend": signals.trend,
        "reduced": signals.reduced,
        "positioning": signals.positioning,
    }
    symbols = [f"A{k}USDT" for k in range(8)]
    start = int(sample.decision[-1])
    stop = start + 3600
    source = tmp_path / "models"
    dest = tmp_path / "ledger"
    for name in groups:
        sub = source / name
        sub.mkdir(parents=True)
        model = dict(
            capital=10000.0,
            lag_hours=1,
            fit_end=utc(0),
            ranking_end=utc(0),
            asof=utc(0),
            spec=dict(symbols=symbols, seconds=3600, kind="rate"),
            scenario=dict(notional=10000.0, costs=dict(spread=4.0, commission=7.5, slippage=2.0)),
        )
        atomic_json(sub / "model.json", model)
    roster, spec = cohorts(source, list(groups), start, stop)
    spec.update(delay=5, timeout=90)
    initialize(dest, source, spec)
    actions = {
        k: dict(
            rate=True,
            weights=dict(zip(symbols, w[-1].tolist(), strict=True)),
            volume=dict.fromkeys(symbols, 1.0e8),
            reinvest=False,
            threshold=0.02,
            due=True,
            stride=6,
        )
        for k, w in groups.items()
    }
    for t in (start, stop):
        price = 100.0 if t == start else 98.0
        stamp = t * 1000
        book = dict(bids=[[price - 0.01, 100.0]], asks=[[price + 0.01, 100.0]], E=stamp - 600)
        live = dict(book, E=stamp + 6000)
        quotes = {s: [price, price - 0.01, price + 0.01] for s in symbols}
        before = {s: dict(book, received=stamp - 500) for s in symbols}
        entries = (
            {
                s: dict(
                    symbol=s,
                    boundary=t,
                    time=stamp + 7000,
                    book=live,
                    rules=dict(minimum=0.001, step=0.001, notional=5.0, tick=0.01),
                )
                for s in symbols
            }
            if t == start
            else {}
        )
        snapshot = dict(boundary=t, before=before, entries=entries, quotes=quotes)
        plans = (
            dict(boundary=t, input_end=t - 3600, issued_ms=stamp - 95000, due=[], targets=actions)
            if t == start
            else None
        )
        funding = dict(boundary=t, rows=[]) if t == start else None
        commit(dest, spec, roster, plans, snapshot, funding)
    report = verify(dest)
    assert report["finished"] and report["hours"] == 1
    assert len({round(r["net"], 5) for r in report["rows"]}) > 1
    for k in groups:
        state = read(dest / k / "paper.json")
        assert not state["invalid"] and state["trades"]
        assert all(v["fee"] > 0 for v in state["trades"])
