from __future__ import annotations
import sys
import hashlib
from pathlib import Path
import numpy as np
from sim.group_ledger import read
from sim.basket import utc
from sim.regime_observation import digest
from sim.position_signals import summarize
from sim.net_rate import factors, signals
from sim.rate_live import decide
from sim.validate_accounts import TradingMonth
from sim.direction_model import scored
from sim.ridge_signal import fitted_inputs
from sim.portfolio_policy import bear_portfolio
from microstructure.position_rest import align
from fresh_trial import ANCHOR, START, END, OBS, REFERENCE, source_view, coverage, adjusted, prior, DEST
from reserved_factors import GROUP, allocation
from position_overlay import PositionInputs, allocate
from position_overlay import WeightPolicy

VALIDATION = read(Path(__file__).parent / "iteration/minute-fills/pressure-gain/inference/validation.json")
assert VALIDATION["model"] == digest(Path(__file__).with_name("position_overlay.py"))
POLICY = WeightPolicy(**VALIDATION["parameters"])

BEGIN = 1798383600
FINISH = 1798426800


def rawproof(panel, t):
    root = OBS / str(t)
    manifest = read(root / "issued.json")
    receipt = read(root / "receipt.json")
    assert (
        receipt["sha256"] == digest(root / "issued.json")
        and manifest["issued_ms"] <= receipt["received"] < 1000 * t
    )
    previous = []
    for i, code in enumerate(panel.symbols):
        file = root / (code + ".json")
        assert digest(file) == manifest["sha256"][file.name]
        data = read(file)
        assert data["time"] == t and data["until"] == t - 3600 and data["asof_ms"] <= manifest["issued_ms"]
        klines = np.array([[float(row[k]) for k in (1, 2, 3, 4, 5, 9)] for row in data["klines"]])
        bars = np.stack(
            [q[-25:, i] for q in (panel.open, panel.high, panel.low, panel.close, panel.volume, panel.buy)],
            axis=1,
        )
        np.testing.assert_allclose(klines, bars, rtol=1e-9, atol=1.0e-9)
        assert all(
            candle[0] == 1000 * hour for candle, hour in zip(data["klines"], panel.time[-25:], strict=True)
        )
        frame = align(data["position"], data["first"], data["until"])
        readings, counts = summarize(frame[-288:])
        assert (counts[-6:, 2:5] >= 8).all()
        previous.append(readings[-6:, 2:5])
    return np.stack(previous, axis=1), receipt


def source_signals(state, t):
    spec = read(DEST / "trial.json")
    model = prior(DEST, REFERENCE)
    view, btc = source_view(state, spec, t)
    p = view.panel
    assert p.time[-1] == t - 7200 and len(p.time) >= 964
    positions, receipt = rawproof(p, t)
    history = [*range(START, END, 3600), *range(BEGIN, t + 1, 3600)]
    first = (ANCHOR - int(p.time[0])) // 3600
    pairs, record = coverage(p, t, first - 44, history)
    initial, revised = adjusted(view, pairs)
    feature = factors(p)
    regular = signals(feature, model["neutral"])
    np.testing.assert_array_equal(regular, initial)
    current = scored(p, model, ANCHOR, 1)
    month = TradingMonth(
        ANCHOR,
        t,
        view,
        first,
        {GROUP: current},
        {},
        fitted_inputs(p, model["regressor"]),
        {GROUP: btc},
        {GROUP: bear_portfolio(feature, model["market_cycle"])},
        {GROUP: regular},
        {},
    )
    steps = []
    checks = []
    index = p.symbols.index("BTCUSDT")
    for jump in range(5, -1, -1):
        boundary = t - 3600 * jump
        phase = (boundary - ANCHOR) // 3600 % 6
        past = len(p.time) - 1 - jump
        assert p.time[past] + 7200 == boundary
        raw, changed = [allocation(month, revised, phase, k, 1)[1][past] for k in (0, 1)]
        breadth = float(np.mean(p.close[past] > p.close[past - 24]))
        high = bool(p.close[past, index] > p.close[past - 168, index])
        contract = bool(breadth >= 0.8 and high and changed.sum() < -0.05)
        values = raw + 0.5 * (changed - raw) if contract else changed
        checks.append(dict(boundary=boundary, phase=phase, eligible=contract, breadth=breadth, rising=high))
        if jump == 0:
            template = decide(view, model, ANCHOR + phase * 3600, t, btc)
            assert template["stride"] == 6 and template["due"]
            np.testing.assert_allclose(list(template["weights"].values()), raw, rtol=0.0, atol=1e-10)
        steps.append(values)
    decisions = np.arange(t - 5 * 3600, t + 1, 3600)
    info = PositionInputs(
        decisions,
        np.stack(steps),
        p.time,
        p.close,
        view.live,
        positions[:, :, 1],
        positions[:, :, 0],
        positions[:, :, 2],
    )
    prediction = allocate(info, POLICY)
    book = np.stack((prediction.original, prediction.trend, prediction.reduced, prediction.positioning))[
        :, -1
    ]
    hash_table = np.stack([p.open, p.high, p.low, p.close, p.volume, p.buy, p.funding]).astype("<f8")
    record.update(
        market_cutoff=t - 3600,
        receipt=receipt,
        anchor=ANCHOR,
        checks=checks,
        trial=digest(DEST / "trial.json"),
        previous=info.original.tolist(),
        ratios=positions.tolist(),
        symbols=list(p.symbols),
        cohort=prediction.participation[-1].tolist(),
        score=prediction.score[-1].tolist(),
        jump=prediction.overheated[-1].tolist(),
        targets=book.tolist(),
        panel=hashlib.sha256(hash_table.tobytes()).hexdigest(),
        btc_prior=hashlib.sha256(np.asarray(btc, dtype="<f8").tobytes()).hexdigest(),
    )
    return record, template


if __name__ == "__main__":
    t = int(sys.argv[2])
    info, proposal = source_signals(Path(sys.argv[1]), t)
    weights = np.array(info["targets"])
    print(
        utc(t),
        info["market_cutoff"],
        info["coverage"],
        info["possible"],
        len(info["checks"]),
        int(sum(info["jump"])),
    )
    print(abs(weights).sum(1), weights.sum(1), abs(weights - weights[:1]).sum(1))
