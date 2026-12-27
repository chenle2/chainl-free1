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
from refit_quotes import HOME, END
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
        later = load(DB if utc(p.time[-1])[:4] == "2026" else EARLY, p).entries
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
    roots = repaired(omit)
    directory = BASE if omit else ROOT
    _, models = load_models(directory / "models", [group])
    registry = read(OUT / "refit.json")
    assert registry["previous"] == digest(OUT / "repaired.json")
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
    return roots, model, markets, start, end, restored


def demonstrate():
    import sqlite3
    from contextlib import closing

    proof = evidence()
    with closing(sqlite3.connect(EARLY.resolve().as_uri() + "?mode=ro", uri=True)) as c:
        reports = c.execute(
            "select symbol,day,digest,coverage,error from readings order by day,symbol"
        ).fetchall()
    assert len(reports) == 15918 and all(row[2] for row in reports)
    assert [list(item) for item in reports] == read(OUT / "position-early/input-receipts.json")
    changed = []
    coverage = []
    for y, omit in [(2024, False), (2025, False), (2026, False), (2026, True)]:
        for group in ALL:
            stage = 1 if group.startswith("confirm-") else 0
            _, _, earlier, _, first, last = source(y, omit, group)
            _, _, after, _, _, _ = regenerate(y, omit, group, stage, "refitted")
            for old, fresh in zip(earlier, after, strict=True):
                label = utc(old.start)[:7]
                assert old.start == fresh.start and fresh.view.panel.symbols == old.view.panel.symbols
                if group == ALL[0]:
                    raw, one = derive(fresh.view, False)
                    extra, two = derive(fresh.view, True)
                    np.testing.assert_array_equal(raw[2], variation(fresh, group))
                    altered = (abs(extra[2] - raw[2]).sum(1) > 1e-8)[fresh.initial :]
                    coverage.append([y, int(omit), label, *one, *two, int(altered.sum())])
                for phase in range(6):
                    a, j = old.plan(group, phase, 1)
                    b, k = fresh.plan(group, phase, 1)
                    assert j == k == 6
                    left = fresh.initial + phase - 1 - 1
                    diff = np.abs(a[left::j] - b[left::k]).sum(1)
                    changed.append(
                        [y, int(omit), label, group, phase, len(diff), int((diff > 1.0e-8).sum()), diff.sum()]
                    )
                    if y == 2026:
                        np.testing.assert_allclose(a[left::j], b[left::j], rtol=1.0e-8, atol=1.0e-9)
            print("信号对照", y, omit, group[:20], len(changed), flush=True)
    write_csv(
        OUT / "signal-adjusted.csv",
        ["年", "排除LAB", "月", "组合", "启动", "决策数", "变化数", "绝对变化之和"],
        changed,
    )
    write_csv(
        OUT / "signal-coverage.csv",
        [
            "年",
            "排除LAB",
            "月",
            *(p + q for p in ["原", "扩充"] for q in ["有效格数", "有值数", "满足合约数的小时", "小时数"]),
            "中性排序变化小时",
        ],
        coverage,
    )
    frozen(
        OUT / "signal-adjusted.json",
        dict(
            markets=proof,
            fit=digest(OUT / "refit.json"),
            readings=digest(OUT / "position-early/input-receipts.json"),
            coverage=digest(OUT / "signal-coverage.csv"),
            changed=digest(OUT / "signal-adjusted.csv"),
        ),
    )


if __name__ == "__main__":
    demonstrate()
