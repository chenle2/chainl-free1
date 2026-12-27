from __future__ import annotations
from dataclasses import replace
import numpy as np
from sim.basket import utc
from sim.group_ledger import read
from sim.regime_observation import digest
from reviewed_prices import signed, restored, sources, POLICY
from minute_table import OUT, RULE
from rollover_trial import source
from without_lab import POOL
from neutral_transfer import variation


def repaired(omit):
    selected = sources()
    if omit:
        selected[2026] = POOL
    return selected


def evidence():
    signed()
    identity = read(OUT / "repaired.json")
    roots = sources()
    assert identity["policy"] == POLICY and not identity["issues"]
    assert all(digest(roots[int(y)] / "panel.npz") == v["after"] for y, v in identity["roots"].items())
    return digest(OUT / "repaired.json")


def arguments(year, access):
    assert year in (2024, 2025, 2026) and access in ("observed", "refitted", "expanded")
    if year == 2026:
        assert access == "expanded"
    controls = (False, True) if year == 2026 else (False,)
    jobs = [
        (year, omit, k, stage, range(6), RULE["times"], access)
        for omit in controls
        for k in range(2)
        for stage in range(4)
    ]
    return jobs, evidence()


def prepared(year, omit, group, stage, access):
    if access != "observed":
        from signal_recovery import regenerate

        return regenerate(year, omit, group, stage, access)
    assert year in (2024, 2025) and not omit
    _, model, original, _, first, last = source(year, omit, group)
    markets = []
    for market in original:
        if stage in (2, 3):
            old = variation(market, group)
            market = replace(market, neutral={group: old})
        markets.append(market)
    return repaired(omit), model, markets, first, last, restored
