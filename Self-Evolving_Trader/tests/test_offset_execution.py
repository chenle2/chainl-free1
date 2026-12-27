import numpy as np
import pytest

from microstructure.watch import atomic_json
from sim.basket import timestamp, utc
from sim.engine import ExecutionCosts
from sim.rate_audit import trace_offset, trace_market
from sim.rate_fit import sample, simulate


@pytest.mark.parametrize("phase", [0, 1, 5, 11])
def test_fill_replay_preserves_idle_start_hours_and_original_cost_model(tmp_path, phase):
    symbols = ["AUSDT", "BUSDT", "CUSDT", "DUSDT"]
    start = timestamp("2026-02-01")
    stop = start + 72 * 3600
    first = start - 40 * 86400
    hours = (stop - first) // 3600
    assets = {
        s: dict(step=0.001, minimum=0.001, notional=5.0, tick=0.01, delivery=stop + 3600) for s in symbols
    }
    atomic_json(
        tmp_path / "pool.json",
        dict(meta=assets, cohorts=[dict(asof=utc(start), source_end=utc(start - 86400), symbols=symbols)]),
    )
    atomic_json(tmp_path / "bars.json", {s: dict(start=first, end=stop - 3600) for s in symbols})
    contents = {}
    for j in range(len(symbols)):
        p = 100 + j + np.sin(0.032 * np.arange(hours + 1) + j)
        bars = np.stack([p[:-1], np.maximum(p[1:], p[:-1]), np.minimum(p[1:], p[:-1]), p[1:]])
        contents[f"s{j}_price"] = np.rint(bars * 1.0e9).astype(np.int64)
        contents[f"s{j}_volume"] = np.array([[1.0e5] * hours, [5.0e4] * hours])
        carry = np.zeros(hours)
        carry[::8] = 0.003
        contents[f"s{j}_carry"] = carry
    np.savez(tmp_path / "panel.npz", **contents)
    costs = dict(spread=4.0, slippage=1.0, commission=5.0)
    model = dict(
        capital=10000.0,
        reinvest=False,
        lag_hours=1,
        threshold=0.005,
        spec=dict(symbols=symbols),
        scenario=dict(costs=costs),
    )
    target = np.tile(np.array([0.25, -0.25, 0.25, -0.25]), (hours, 1))
    target[980:] *= -1.0

    def strategy(view, begin):
        assert view.panel.time[begin] == start + phase * 3600
        return target, 12

    rows, trades, _ = trace_offset(tmp_path, model, start, stop, strategy, None, None, phase)
    assert len(rows) == 72 and timestamp(trades[0][0]) == start + phase * 3600
    assert all(row[1] == 0.0 for row in rows[:phase])
    view, initial = sample(tmp_path, "4", start, stop)
    result = simulate(view, target, initial + phase, 12, 10000.0, 10000.0, ExecutionCosts(**costs), 1, 0.005)
    np.testing.assert_allclose([r[1] for r in rows[phase:]], result[0], atol=1.0e-8)
    if phase == 0:
        assert trace_market(tmp_path, model, start, stop, strategy, None, None)[:2] == (rows, trades)
    with pytest.raises(ValueError):
        trace_offset(tmp_path, model, start, stop, strategy, None, None, 72)
