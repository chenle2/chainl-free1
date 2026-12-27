from __future__ import annotations
import numpy as np
from pressure_inputs import load_data
from pressure_position import overlap
from pressure_risk import risk_data
from pressure_factors import signals
from pressure_spreads import tables
from pressure_imbalance import calculate


def cache_signals(y, o):
    market = load_data(y, o, True)
    spot = tables(market)[2]
    signal = {k: [] for k in ("rank", "combined", "jump", "cash")}
    for ix, (a, b) in enumerate(market.spans):
        raw = market.series[ix]
        levels = overlap(signals(raw, b - a))
        signal["rank"].append(levels[3])
        signal["combined"].append(levels[6])
        signal["cash"].append(calculate(raw, spot[ix], b - a)[7])
        signal["jump"].append(risk_data(raw, b - a, market.targets[a:b, 0])[1])
    return market, {k: np.vstack(v) for k, v in signal.items()}
