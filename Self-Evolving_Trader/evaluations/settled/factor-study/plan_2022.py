from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import sqlite3
from contextlib import closing
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import timestamp, utc
from sim.ridge_signal import prepare
from sim.rate_fit import sample, month_edges
from sim.direction_model import scored
from sim.cycle_study import history
from sim.portfolio_policy import bear_portfolio
from sim.adaptive import normalized
from sim.validate_accounts import TradingMonth, load_models
from sim.net_rate import factors, signals, weights
from sim.signals import ema, changes, volatility
from sim.position_signals import load
from sim.rate_audit import write_csv
from reserved_factors import GROUP
from slow_clock import pair
from family_benchmark import build, approved, filters
from family_coverage import participant
from pace_study import compile_grid, PROGRAMS
from participants import relative
from assemble import ROOT
from collect_2022 import HOME, PLAN, DB, START, END
from fit_2022 import roots, write_data
from normalized_2022 import TERMS, settlement

FIT = HOME / "fits-corrected"
DEST = HOME / "strategy-inputs"
NAMES = ("regime-half", "relative-ratio-buffer", "ridge-short", "base-relative", "equal-short", "equal-long")


def validation():
    settlement()
    n = read(HOME / "normalized.json")
    assert n["plan"] == PLAN and n["settlement"] == TERMS and n["hours"] == 174736
    panel = roots("corrected")[2022]
    assert all(digest(panel / k) == v for k, v in n["panel"]["files"].items())
    registry = read(FIT / "registry.json")
    assert registry["design"] == PLAN and registry["kind"] == "corrected"
    assert all(digest(Path(k)) == v for k, v in registry["input"].items())
    assert all(digest(FIT / k) == v for k, v in registry["tables"].items())
    pos = read(HOME / "position-evidence.json")
    assert pos["plan"] == PLAN and len(pos["rows"]) == 8001
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "select symbol,day,digest,coverage,error from readings order by day,symbol"
        ).fetchall()
    assert pos["rows"] == [list(x) for x in rows] and all(r[2] or r[4] == "404" for r in rows)
    return digest(HOME / "position-evidence.json")


def regime(view, mo):
    p = view.panel
    observations = load(DB, p).entries
    delta = observations[:, :, 3] - observations[:, :, 4]
    premium = 0.25 * relative(delta, view.live)
    log = np.log(p.close)
    trend = changes(log, 336) / (volatility(changes(log, 1), 144) * np.sqrt(336))
    carry = 0.35 * normalized(ema(-p.funding / p.open, 336))
    assert np.isfinite(trend).all() and np.isfinite(premium).all()
    original = weights(trend + carry, 1, "both", 2)
    np.testing.assert_array_equal(original, mo.neutral[GROUP])
    selected = weights(trend + carry + np.where(trend * carry < 0.0, 0.0, premium), 1, "both", 2)
    return observations, selected


def create_month(a, b, config):
    source = roots(config)
    prices, times = history(source, START, END)
    policies = approved()
    _, models = load_models(ROOT / "models", [GROUP])
    strategy = models[GROUP]
    filters(strategy, policies)
    key = utc(a)[:7]
    view, initial = sample(source[2022], "20", a, b)
    p = view.panel
    assert initial == 960 and p.time[initial] == a and len(p.symbols) == 20
    folder = HOME / ("fits-" + config)
    d = read(folder / "directions.json")
    assert d["config"] == strategy["direction"]["config"]
    monthly = d["months"][key]
    assert timestamp(monthly["end"]) <= a - 10800
    direction = dict(strategy["direction"], months={key: monthly})
    rule = strategy["market_cycle"]
    with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
        assert np.array_equal(f["time"], p.time) and list(f["symbols"]) == list(p.symbols)
        assert int(f["prior"]) <= a - 10800
        data = prepare(p, {"risk_ridge_48": normalized(f["prediction"])})
    previous = p.time - rule["days"] * 86400
    ids = times.searchsorted(previous)
    assert rule["days"] == 200 and np.array_equal(times[ids], previous)
    terms = factors(p)
    params = dict(strategy, regressor={}, direction=direction)
    local = scored(p, params, a, 2)
    neutral = signals(terms, params["neutral"])
    for label, r in policies.items():
        if "regressor" in r:
            policies[label] = dict(r, regressor={})
    mo = TradingMonth(
        a,
        b,
        view,
        initial,
        {GROUP: local},
        {},
        data,
        {GROUP: prices[ids]},
        {GROUP: bear_portfolio(terms, rule)},
        {GROUP: neutral},
        {},
    )
    return mo, policies


def schedules(task):
    a, b, config = task
    mo, policies = create_month(a, b, config)
    view = mo.view
    panel = view.panel
    first = mo.initial
    stamp = utc(a)[:7]
    obs, proposal = regime(view, mo)
    size = len(panel.time) - first
    targets = np.zeros((size, len(NAMES), 20))
    allowed = np.zeros((size, len(NAMES)), dtype=bool)
    unavailable = []
    ordered = participant(NAMES[1])
    times = np.arange(size)
    ids = times + first - 2
    live = view.live[ids]
    ok = np.isfinite(obs[ids, :, 3]) & np.isfinite(obs[ids, :, 4]) & live
    assert np.array_equal(panel.time[ids] + 7200, panel.time[first:])
    base = np.zeros((72, 2, size // 6, 20))
    ticks = np.zeros((72, size // 6), dtype=bool)
    for phase in range(72):
        slots = np.arange(phase, size, 6)
        idx = first + slots - 2
        places = slots // 6
        old, new = pair(mo, proposal, phase)
        base[phase, 0, places] = old[idx]
        base[phase, 1, places] = new[idx]
        ticks[phase, places] = True
        if phase >= 6:
            continue
        plans = build([mo], {mo.start: proposal}, policies, phase)
        for col, name in enumerate(NAMES):
            if name == NAMES[1]:
                continue
            assert plans[name][mo.start][0] == panel.symbols and plans[name][mo.start][2] == 6
            signals_here = plans[name][mo.start][1]
            targets[slots, col] = signals_here[idx]
            allowed[slots, col] = True
        np.testing.assert_allclose(targets[slots, 0], base[phase, 1], rtol=0, atol=1.0e-10)
        np.testing.assert_allclose(targets[slots, 3], base[phase, 0], rtol=0, atol=1.0e-10)
        direct, flags, missing = compile_grid(
            obs[:, :, 3], obs[:, :, 4], view, first, phase, ordered, PROGRAMS[NAMES[1]]
        )
        assert len(missing) + flags.sum() == len(slots)
        targets[slots, 1] = direct[idx]
        allowed[slots, 1] = flags[slots]
        unavailable.extend([[phase, *r] for r in missing])
    assert np.array_equal(allowed[:, 1], ok.all(1))
    assert np.all(allowed[:, [0, 2, 3, 4, 5]])
    assert (targets[:, 2] <= 0).all() and abs(targets[~allowed]).sum() == 0.0
    assert (
        np.isfinite(targets).all()
        and abs(targets).max() <= 0.250001
        and abs(targets).sum(axis=2).max() <= 1.000001
    )
    assert (
        np.isfinite(base).all() and abs(base).max() <= 0.250001 and abs(base).sum(axis=-1).max() <= 1.000001
    )
    signals_changed = int((abs(targets[:, 0] - targets[:, 3]).sum(1) > 1.0e-8).sum())
    changed = abs(targets[:, 0] - targets[:, 3]).sum(1)
    coverage = [
        stamp,
        size,
        int(live.sum()),
        int(ok.sum()),
        int((ok.sum(1) >= 16).sum()),
        len(unavailable),
        signals_changed,
        float(changed.mean()),
    ]
    print(coverage, flush=True)
    if config != "corrected":
        return
    file = DEST / (stamp + ".npz")
    write_data(
        file,
        dict(
            symbols=np.asarray(panel.symbols),
            clock=panel.time[first:],
            seen=allowed,
            targets=targets,
            schedules=ticks,
            versions=base,
        ),
    )
    return file.name, digest(file), coverage, unavailable


def run(mode, workers):
    assert 1 <= workers <= 6 and mode in ("test", "final")
    if mode == "test":
        a, b = next(iter(month_edges(START, END)))
        schedules((a, b, "original"))
        return
    proof = validation()
    DEST.mkdir(exist_ok=True)
    work = [(a, b, "corrected") for a, b in month_edges(START, END)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        res = list(pool.map(schedules, work))
    assert len(res) == 12
    stats = [r[2] for r in res]
    gaps = [g for r in res for g in r[3]]
    write_csv(
        DEST / "monthly.csv",
        "月份 时数 有效合约小时 有持仓合约小时 覆盖十六合约小时 持仓差异缺少完整名单 变化小时 平均变化".split(),
        stats,
    )
    write_csv(DEST / "gaps.csv", "时点 时间 不可用合约".split(), gaps)
    files = {r[0]: r[1] for r in res}
    files.update({f: digest(DEST / f) for f in ("monthly.csv", "gaps.csv")})
    frozen(
        DEST / "registry.json",
        dict(
            plan=PLAN,
            settlement=TERMS,
            prices=digest(HOME / "normalized.json"),
            positions=proof,
            model=digest(FIT / "registry.json"),
            source=digest(Path(__file__)),
            files=files,
            order=list(NAMES),
        ),
    )
    print("有效", sum(r[1] for r in stats), len(gaps), sum(r[6] for r in stats))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
