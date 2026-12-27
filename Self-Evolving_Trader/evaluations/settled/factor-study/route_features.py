import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.position_signals import load
from family_benchmark import approved, build, suites
from family_coverage import participant
from mixed_positions import data
from pace_study import compile_grid, PROGRAMS, ARCHIVE, DB
from minute_table import OUT
from reserved_factors import verify

HOME = OUT / "strategy-routing"
RULE = "ece93e321882fc5d46303379232c6e2dbfb2111a5f14ca8d277026b2bb7568e7"
GROUPS = ("regime-half", "relative-ratio-buffer", "ridge-short", "equal-long", "flat")
PRICE = (
    "btc6",
    "btc24",
    "btc168",
    "mean6",
    "mean24",
    "mean168",
    "breadth6",
    "breadth24",
    "breadth168",
    "dispersion6",
    "dispersion24",
    "volatility24",
    "drawdown24",
    "market_coherence",
)
FLOW = (
    "active6",
    "active24",
    "buyers6",
    "volume24",
    "interest6",
    "interest24",
    "interest_positive",
    "leader_gap",
    "leader_dispersion",
    "accounts",
    "concentration6",
    "funding24",
    "funding_dispersion",
    "liquid20",
)
PORT = (
    "base_net",
    "base_abs",
    "short_ret6",
    "short_ret24",
    "direct_ret6",
    "direct_ret24",
    "base_ret6",
    "base_ret24",
    "base_orderflow",
    "short_orderflow",
    "direct_orderflow",
    "base_interest",
    "short_interest",
    "base_gap",
    "cap_base",
    "cap_short",
    "cap_direct",
    "base_short_overlap",
    "base_direct_overlap",
)
COLUMNS = PRICE + FLOW + PORT


def check():
    p = OUT / "strategy-routing.json"
    assert digest(p) == RULE
    spec = read(p)
    assert tuple(spec["roster"]) == GROUPS and all(digest(OUT / k) == v for k, v in spec["sources"].items())


def inputs(m, observed, weights):
    view = m.view
    panel = view.panel
    n = m.initial
    stops = np.arange(n - 2, len(panel.time) - 2)
    assert np.array_equal(panel.time[stops] + 7200, panel.time[n:])
    price = np.log(panel.close)

    def change(x, h):
        return x[stops] - x[stops - h]

    def recent(x, h):
        return change(x.cumsum(0), h)

    def avg(z):
        return np.nanmean(z, axis=1)

    def med(z):
        return np.nanmedian(z, axis=1)

    valid = view.live[stops] & view.live[stops - 168]
    assert valid.sum(1).min() >= 12

    def masked(z):
        return np.where(valid, z, np.nan)

    btc = panel.symbols.index("BTCUSDT")
    gains = [masked(change(price, h)) for h in (6, 24, 168)]
    series = np.diff(price, axis=0, prepend=price[:1])
    hist = np.lib.stride_tricks.sliding_window_view(series, 24, axis=0)[stops - 23]
    last = np.lib.stride_tricks.sliding_window_view(price, 24, axis=0)[stops - 23]
    market = np.nanmean(np.where(valid[:, :, None], hist, np.nan), axis=1)
    volatility = np.sqrt(np.mean(market**2, axis=1))
    level = np.sqrt(avg(masked((hist**2).mean(2))))
    drop = avg(masked(price[stops] - last.max(2)))
    primary = [
        *[v[:, btc] for v in gains],
        *[avg(v) for v in gains],
        *[avg(masked(v > 0)) for v in gains],
        *[np.nanstd(v, axis=1) for v in gains[:2]],
        volatility,
        drop,
        volatility / np.maximum(level, 1.0e-10),
    ]
    qty = panel.volume
    buy = panel.buy
    trades = [masked(2 * recent(buy, h) / np.maximum(1.0e-9, recent(qty, h)) - 1) for h in (6, 24)]
    dollars = panel.close * panel.volume
    total = recent(dollars, 24)
    normal = recent(dollars, 168) / 7
    interest = [masked(change(observed[:, :, 0], i)) for i in (6, 24)]
    accounts = masked(observed[stops, :, 4])
    gap = masked(observed[stops, :, 3]) - accounts
    funding = masked(recent(panel.funding / panel.open, 24))
    six = recent(dollars, 6)
    share = six / np.maximum(1.0e-8, six.sum(1, keepdims=True))
    others = [
        med(trades[0]),
        med(trades[1]),
        avg(masked(trades[0] > 0)),
        med(masked(np.log((1.0 + total) / (1.0 + normal)))),
        med(interest[0]),
        med(interest[1]),
        avg(np.where(np.isfinite(interest[1]), interest[1] > 0, np.nan)),
        med(gap),
        np.nanstd(gap, axis=1),
        med(accounts),
        np.sum(share**2, axis=1),
        med(funding),
        np.nanstd(funding, axis=1),
        np.log1p(med(masked(view.volume[stops]))),
    ]
    base, direct, short = weights[:, 0], weights[:, 1], weights[:, 2]

    def dot(w, v):
        return np.nansum(w * v, axis=1)

    def lost(w):
        cap = np.minimum(0.25, view.volume[stops] * 0.0025 / 9800)
        return np.maximum(abs(w) - cap, 0).sum(1)

    def same(a, b):
        return np.where(a * b > 0, np.minimum(abs(a), abs(b)), 0).sum(1)

    extra = [
        base.sum(1),
        abs(base).sum(1),
        *[dot(w, g) for w in (short, direct, base) for g in gains[:2]],
        *[dot(w, trades[0]) for w in (base, short, direct)],
        dot(base, interest[1]),
        dot(short, interest[1]),
        dot(base, gap),
        *[lost(w) for w in (base, short, direct)],
        same(base, short),
        same(base, direct),
    ]
    result = np.column_stack(primary + others + extra)
    assert result.shape == (len(stops), len(COLUMNS)) and not np.isinf(result).any()
    return result


def history(m, year):
    early = load(ARCHIVE, m.view.panel).entries
    src = (
        DB
        if year == 2026
        else OUT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    new = load(src, m.view.panel).entries
    both = np.isfinite(new) & np.isfinite(early)
    np.testing.assert_array_equal(early[both], new[both])
    return np.where(np.isfinite(new), new, early)


def calculate(job):
    year, omit = job
    _, _, months, start, end, _, raw = data(year, omit)
    model = approved()
    simple = participant(GROUPS[1])
    observed = {m.start: history(m, year) for m in months}
    rows = (end - start) // 3600
    points = np.arange(start, end, 3600)
    weights = np.zeros((rows, len(GROUPS), 20))
    allowed = np.zeros((rows, len(GROUPS)), dtype=bool)
    symbols = np.empty((rows, 20), dtype="U32")
    for phase in range(6):
        schedule = build(months, raw, model, phase)
        for m in months:
            panel = m.view.panel
            before = m.initial
            spot = int((m.start - start) // 3600)
            stop = int((m.end - start) // 3600)
            events = np.arange(phase, stop - spot, 6)
            when = spot + events
            indices = before + events - 2
            assert np.array_equal(points[when], panel.time[indices] + 7200)
            symbols[when] = panel.symbols
            for col in (0, 2, 3):
                ids, w, step = schedule[GROUPS[col]][m.start]
                assert step == 6 and ids == panel.symbols
                weights[when, col] = w[indices]
                allowed[when, col] = True
            obs = observed[m.start]
            direct, active, missing = compile_grid(
                obs[:, :, 3], obs[:, :, 4], m.view, before, phase, simple, PROGRAMS[GROUPS[1]]
            )
            assert int(active.sum()) + len(missing) == len(events)
            valid = active[events]
            weights[when, 1] = direct[indices]
            allowed[when, 1] = valid
            allowed[when, 4] = True
        print(job, phase, "目标已核对", flush=True)
    assert np.all(allowed[:, 0]) and weights.shape[0] == len(points)
    assert abs(weights).sum(2).max() < 1.000001 and abs(weights).max() < 0.250001
    assert not weights[:, 4].any() and not np.any(weights[~allowed])
    assert not omit or np.all(symbols != "LABUSDT")
    matrix = []
    for m in months:
        a = int((m.start - start) // 3600)
        b = int((m.end - start) // 3600)
        matrix.append(inputs(m, observed[m.start], weights[a:b]))
    vector = np.vstack(matrix)
    assert len(vector) == rows
    name = f"{year}-{int(omit)}"
    f = HOME / (name + ".npz")
    np.savez_compressed(f, clock=points, inputs=vector, targets=weights, seen=allowed, symbols=symbols)
    frozen(
        HOME / (name + ".json"),
        dict(
            rule=RULE,
            code=digest(Path(__file__)),
            columns=COLUMNS,
            strategies=GROUPS,
            begin=start,
            end=end,
            rows=rows,
            missing=int(np.isnan(vector).sum()),
            inactive=int(np.sum(~allowed[:, 1])),
            sha=digest(f),
        ),
    )
    return name, len(vector), int(np.isnan(vector).sum()), int(np.sum(~allowed[:, 1]))


def main(workers):
    check()
    verify()
    HOME.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(calculate, suites)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
