from __future__ import annotations

import numpy as np
from weekday_check import sample_month, FOLDER, utc, timestamp
from weekday_protection import CHOICES
from weekday_drivers import plan
from rank_features import inputs
from assemble import ARCHIVE, load, align, apply_patches
from sim.net_rate import weights
from sim.signals import changes, ema, volatility
from sim.adaptive import normalized
from sim.group_ledger import frozen

OUT = FOLDER / "cases"
TARGET = "EVAAUSDT"


def evaluate(start):
    a = timestamp("2026-12-01")
    _, mo, standard = sample_month((a, timestamp("2026-12-25")))
    view = mo.view
    p = view.panel
    quotes = load(ARCHIVE, p)
    ref = align(p, mo.initial)
    apply_patches(p, ref)
    scores = {
        tag: raw
        for tag, amount, raw in inputs(view, mo.initial)
        if (tag, amount) in (("固定规则", 1.0), ("大户相对全体", 0.25))
    }
    base = scores["固定规则"]
    forecast = scores["大户相对全体"]
    tilt = weights(forecast, 1, "both", 2)
    clock = timestamp(start)
    i = int(np.searchsorted(p.time, clock))
    assert p.time[i] == clock
    phase = (i - mo.initial) % 48
    first = mo.initial + phase
    calendar = p.time[first::48]
    day = CHOICES["2026-12", phase][1]
    pause = ((calendar // 86400 + 3) % 7) == day
    pause[0] = False
    assert not pause[(i - first) // 48]
    tick = i - 2
    cutoff = p.time[tick] + 3600
    decision = dict(
        clock=clock, until=int(cutoff), phase=phase, hold_day=day + 1, names=list(p.symbols), asset=TARGET
    )
    assert cutoff == clock - 3600
    terms = []
    z = np.log(p.close)
    vol = volatility(changes(z, 1), 144)
    trend = changes(z, 336) / np.maximum(1.0e-9, vol * np.sqrt(336))
    funding = normalized(ema(-p.funding / p.open, 336))
    for j, key in enumerate(p.symbols):
        obs = quotes.entries[tick, j]
        q = p.volume[tick - 5 : tick + 1, j]
        b = p.buy[tick - 5 : tick + 1, j]
        previous = quotes.entries[tick - 24, j]
        data = dict(
            symbol=key,
            price=float(p.close[tick, j]),
            rank_before=int(1 + (base[tick] > base[tick, j]).sum()),
            rank_after=int(1 + (forecast[tick] > forecast[tick, j]).sum()),
            score=float(base[tick, j]),
            trend=float(trend[tick, j]),
            fund=float(funding[tick, j] * 0.35),
            adjustment=float(forecast[tick, j] - base[tick, j]),
            old=float(standard[tick, j]),
            new=float(tilt[tick, j]),
            volatility=float(vol[tick, j]),
            big=float(np.exp(obs[3])),
            individuals=float(np.exp(obs[4])),
            oi_day=float(np.expm1(obs[0] - previous[0])),
            basis=float(1.0e4 * (p.close[tick, j] / ref[tick, j] - 1.0)),
            flow=float(2.0 * b.sum() / q.sum() - 1),
            day=float(p.close[tick, j] / p.close[tick - 24, j] - 1),
            week=float(p.close[tick, j] / p.close[tick - 168, j] - 1),
            drawdown=float(1.0 - p.close[tick, j] / np.max(p.high[tick - 168 : tick + 1, j])),
        )
        assert abs(data["score"] - data["trend"] - data["fund"]) < 1.0e-8
        terms.append(data)
    decision["attributes"] = terms
    assert np.isfinite([[q for q in z.values() if isinstance(q, float)] for z in terms]).all()
    cases = OUT / str(clock)
    frozen(cases / "information.json", decision)
    pnl, control = plan(mo, first, standard, pause)
    gains, selected = plan(mo, first, tilt, pause)
    left = i - first
    right = left + 48
    assert len(pnl) >= right
    impact = selected[left:right] - control[left:right]
    changed = []
    for col, key in enumerate(p.symbols):
        increment = impact[:, col, :4].sum(axis=0)
        if abs(increment).sum() < 1.0e-9 and key != TARGET:
            continue
        changed.append(
            dict(
                symbol=key,
                total=float(increment[0]),
                price=float(increment[1]),
                funding=float(increment[2]),
                cost=float(increment[3]),
                open=float(p.open[i, col]),
                close=float(p.close[i + 47, col]),
                old=float(control[left, col, 6]),
                new=float(selected[left, col, 6]),
            )
        )
    owned = dict(
        start=clock,
        end=clock + 48 * 3600,
        baseline=float(pnl[left:right].sum()),
        augmented=float(gains[left:right].sum()),
        impact=changed,
        price_window=48,
    )
    assert abs(owned["augmented"] - owned["baseline"] - sum(x["total"] for x in changed)) < 1.0e-6
    frozen(cases / "observed.json", owned)
    print(start, phase, round(owned["baseline"], 3), round(owned["augmented"], 3), flush=True)
    print(next(t for t in terms if t["symbol"] == TARGET), flush=True)
    print(next(t for t in changed if t["symbol"] == TARGET), flush=True)


if __name__ == "__main__":
    for start in ("2026-12-03T00:00:00Z", "2026-12-10T04:00:00Z"):
        evaluate(start)
