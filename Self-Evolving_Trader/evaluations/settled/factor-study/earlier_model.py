from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import numpy as np
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.direction_model import scored
from sim.rate_fit import sample, month_edges
from sim.adaptive import normalized
from sim.net_rate import weights, signals, factors
from sim.signals import ema, volatility, changes
from sim.ridge_signal import prepare
from sim.validate_accounts import load_models, TradingMonth
from sim.cycle_study import history
from sim.portfolio_policy import bear_portfolio
from sim.position_signals import load
from sim.rate_audit import write_csv
from sim.group_ledger import frozen
from participants import relative
from neutral_complete import DB
from weekday_extra import NAMES as WEEK, arms_extended
from weekday_check import RULE, sample_month
from iteration_study import CACHE
from without_lab import BASE, ALL
from assemble import ARCHIVE, ROOT
from refit_early import HOME, END
from tape_correction import selected, prices
from check_early_hours import PLAN, EXPECTED
from minute_table import OUT
from repair_conditions import repaired, restored, evidence
from rollover_trial import source
from neutral_transfer import variation

EARLY = OUT / "position-early/positioning.sqlite3"


def derive(view, complete):
    p = view.panel
    early = load(ARCHIVE, p).entries
    names = early
    if complete:
        directory = OUT / "position-2023/positioning.sqlite3" if utc(p.time[-1])[:4] == "2023" else EARLY
        later = load(DB if utc(p.time[-1])[:4] == "2026" else directory, p).entries
        known = np.isfinite(later) & np.isfinite(early)
        np.testing.assert_array_equal(later[known], early[known])
        names = np.where(np.isfinite(later), later, early)
    delta = names[:, :, 3] - names[:, :, 4]
    premium = 0.25 * relative(delta, view.live)
    trend = changes(np.log(p.close), 336) / (volatility(changes(np.log(p.close), 1), 144) * np.sqrt(336))
    carry = 0.35 * normalized(ema(-p.funding / p.open, 336))
    base = trend + carry
    arrays = [
        weights(x, 1, "both", 2)
        for x in (base, base + premium, base + np.where(trend * carry < 0.0, 0.0, premium))
    ]
    np.testing.assert_array_equal(arrays[0], weights(factors(p)["momentum_carry", 336], 1, "both", 2))
    check = np.isfinite(delta)[40 * 24 - 288 :] & view.live[40 * 24 - 288 :]
    available = view.live[40 * 24 - 288 :].sum()
    return arrays, [int(available), int(check.sum()), int(np.sum(check.sum(1) >= 16)), len(check)]


def further_week(market, live, access):
    assert access in ("refitted", "expanded")
    w = signals(factors(live.panel), RULE)
    outputs, _ = derive(live, access == "expanded")
    np.testing.assert_array_equal(w, outputs[0])
    if access == "refitted":
        old = arms_extended(replace(market, view=live), outputs[0])
        for i, n in enumerate(WEEK, 1):
            np.testing.assert_array_equal(old[n], outputs[i])
    return w, dict(zip(WEEK, outputs[1:], strict=True))


def adjusted(registry, model, p, first, stamp, omit):
    path = HOME / f"{int(omit)}-{stamp}.npz"
    assert digest(path) == registry["files"][path.name]
    with np.load(path, allow_pickle=False) as z:
        assert list(z["symbols"]) == list(p.symbols) and np.array_equal(z["time"], p.time)
        assert int(z["prior"]) <= p.time[first - 3]
        assert model["spec"]["members"][0]["base"] == "ridge"
        return prepare(p, {"risk_ridge_48": normalized(z["prediction"])})


def regenerate(year, omit, group, stage, access):
    assert access in ("refitted", "expanded")
    assert not omit and year in (2023, 2024, 2025, 2026)
    roots = selected()
    directory = BASE if omit else ROOT
    _, models = load_models(directory / "models", [group])
    registry = read(OUT / "refit-2023.json")
    assert registry["previous"] == digest(OUT / "fixed-2023.json")
    direction = HOME / f"direction-{int(omit)}.json"
    assert digest(direction) == registry["files"][direction.name]
    learned = read(direction)
    old = models[group]
    assert learned["config"] == old["direction"]["config"]
    model = dict(old, direction=dict(old["direction"], months=learned["months"]))
    start = timestamp(f"{year}-01-01")
    end = min(timestamp(f"{year + 1}-01-01"), END)
    price, times = history(roots, start, end)
    policy = model["market_cycle"]
    markets = []
    for left, right in month_edges(start, end):
        key = utc(left)[:7]
        view, first = sample(roots[year], "20", left, right)
        p = view.panel
        data = adjusted(registry, model, p, first, key, omit)
        constants = factors(p)
        previous = p.time - policy["days"] * 86400
        idx = times.searchsorted(previous)
        assert np.array_equal(times[idx], previous)
        neutral = signals(constants, model["neutral"])
        if stage in (2, 3):
            basket, _ = derive(view, access == "expanded")
            np.testing.assert_array_equal(basket[0], neutral)
            neutral = basket[2]
        active = scored(p, model, left, model["lag_hours"] + 1)
        mo = TradingMonth(
            left,
            right,
            view,
            first,
            {group: active},
            {},
            data,
            {group: price[idx]},
            {group: bear_portfolio(constants, policy)},
            {group: neutral},
            {},
        )
        markets.append(mo)
    return roots, model, markets, start, end, prices if year == 2023 else restored


def verify():
    import sqlite3
    from contextlib import closing

    assert digest(PLAN) == EXPECTED
    prior = OUT / "position-2023"
    with closing(
        sqlite3.connect((prior / "positioning.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        dates = conn.execute(
            "select symbol,day,digest,coverage,error from readings order by day,symbol"
        ).fetchall()
    assert len(dates) == 8248 and [list(x) for x in dates] == read(prior / "input-receipts.json")
    assert all(x[2] or "404" in x[-1] for x in dates)
    identity = read(OUT / "fixed-2023.json")
    ref = read(OUT / "refit-2023.json")
    assert ref["previous"] == digest(OUT / "fixed-2023.json") and identity["criteria"] == EXPECTED
    assert all(digest(selected()[int(r[0])] / "panel.npz") == r[3] for r in identity["periods"])
    assert ref["market"] == evidence()
    return digest(OUT / "refit-2023.json")


def arguments(year, access):
    assert year in (2023, 2024, 2025) and access == "chronological"
    jobs = [(year, False, k, stage, range(6), (0, 60, 180), access) for k in range(2) for stage in range(4)]
    return jobs, verify()
