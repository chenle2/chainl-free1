from __future__ import annotations
from pathlib import Path
from contextlib import closing
import argparse, csv, math, sqlite3, time, zlib
import numpy as np
from sim.basket import utc, timestamp, load_panel
from sim.net_rate import from_frame, factors, signals, weights
from sim.ridge_signal import fitted_inputs
from sim.direction_model import scored
from sim.portfolio_policy import bear_portfolio
from sim.validate_accounts import TradingMonth
from sim.rate_live import decide
from sim.position_signals import summarize
from sim.adaptive import normalized
from sim.signals import ema, changes, volatility
from sim.group_ledger import read, frozen, cohorts, initialize, verify
from sim.regime_observation import digest
from sim.participant_weights import compose
from sim import synchronized, paper
from sim.model_set import save
from microstructure.position_rest import align
from microstructure.positioning import FIELDS
from live_disparity import source_weights
from live_inputs import HOME as OBS, STUDY
from participants import relative
from reserved_factors import GROUP, allocation
from minute_table import OUT
from starter_inputs import D, A
from neutral_complete import DB
from live_participant import OPTIONS

LIVE = Path("evaluations/live")
DEST = LIVE / "forward"
MODELS = A / "models"
SPEC = OUT / "fresh-comparison.json"
RULE = "6b9de31efe9813ba1c9e3be45dc9c99687e4a37e9669c3f13e2a85eecfdb208f"
PLAN = read(SPEC)
START = timestamp(PLAN["start"])
END = timestamp(PLAN["end"])
ANCHOR = timestamp(PLAN["anchor"])
TIME_STEP = 3600
CONFIG = {3: "blend-half", 5: "blend-third", 6: "paired-third", 7: "regime-half"}
CLASSIC = ("equal-long", "equal-short", "rate-short", "ridge-short", "growth-short", "cycle-momentum", "rate")
LARGE = {"positions-6h": 6, "positions-12h": 12, "positions-24h": 24}
PERM = {s: v for s, v in OPTIONS.items() if s != "relative-ratio"}
REFERENCE = "base-relative"
SIGNED = "9d7986f2cc05ac0e537666ea01a826be674e7511d1f7dc42debffab812bae3e8"
RECORD_FILES = (
    "starter_inputs.py",
    "live_inputs.py",
    "live_disparity.py",
    "live_participant.py",
    "reserved_factors.py",
    "participants.py",
    "component_replay.py",
    "mixed_positions.py",
    "fresh_trial.py",
)


def reports():
    assert digest(SPEC) == RULE and all(digest(OUT / f) == s for f, s in PLAN["sources"].items())
    assert digest(D / "sample.sqlite3") == read(A / "opening-inputs.json")["sha256"]
    with (OUT / "change-limit/conclusions.csv").open(encoding="utf-8-sig") as f:
        confirmed = {int(r[0]) for r in list(csv.reader(f))[1:] if r[-2:] == ["1", "1"]}
    assert confirmed == set(PLAN["versions"]) == set(CONFIG)
    code = Path(paper.__file__).resolve().parents[1]
    manifest = read(code / "evaluations/settled/source.sha256.json")
    assert manifest["sha256"] == SIGNED
    assert all(digest(code / k) == v for k, v in manifest["files"].items())
    return {s: digest(STUDY / s) for s in RECORD_FILES}


def prior(path, key):
    spec = read(path / "trial.json")
    file = path / key / "model.json"
    assert digest(file) == spec["versions"][key]
    return read(file)


def make_models(state):
    origin = state / "synchronized"
    roster = {s: prior(origin, s) for s in CLASSIC}
    roster[REFERENCE] = prior(LIVE / "confirmation", GROUP)
    roster.update({s: prior(LIVE / "disparity", s) for s in LARGE})
    roster.update({s: prior(LIVE / "participation", s) for s in PERM})
    for flag, label in CONFIG.items():
        roster[label] = dict(roster[REFERENCE], variant=dict(index=flag, approval=RULE))
    assert len(roster) == 18 and len({r["asof"] for r in roster.values()}) == 1
    assert all(r["spec"]["symbols"] == roster[REFERENCE]["spec"]["symbols"] for r in roster.values())
    return roster


def startup(state):
    assert int(time.time()) < START
    origin = state / "synchronized"
    initial = read(origin / "trial.json")
    assert START == initial["end"] and (START - ANCHOR) % (144 * 3600) == 0
    made = make_models(state)
    signatures = save(MODELS, made)
    roster, meta = cohorts(MODELS, list(made), START, END)
    assert signatures == meta["versions"]
    spec = dict(
        meta,
        forecast_start=ANCHOR,
        delay=initial["delay"],
        timeout=initial["timeout"],
        lead=initial["lead"],
        method=RULE,
        release=SIGNED,
        sources=reports(),
        parent=digest(origin / "trial.json"),
    )
    assert spec["capital"] == 10000 and spec["delay"] == 5 and spec["lead"] == 480 and spec["timeout"] == 90
    initialize(DEST, MODELS, spec)
    print("初始化", len(roster), utc(START), utc(END), digest(DEST / "trial.json"))


def cohort():
    spec = read(DEST / "trial.json")
    assert (spec["method"], spec["release"], spec["sources"]) == (RULE, SIGNED, reports())
    models, other = cohorts(DEST, list(spec["versions"]), START, END)
    assert all(other[k] == v for k, v in spec.items() if k in other)
    return models, spec


def cache_window(frame, store, begin, stop, values, stamp):
    hashes = []
    with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for j, name in enumerate(frame.symbols):
            rows = con.execute(
                "select day,digest,samples from readings where day>=? and day<? and symbol=? and digest!='' order by day",
                (begin, stop, name),
            ).fetchall()
            assert [r[0] for r in rows] == list(range(begin, stop, 86400))
            for day, h, payload in rows:
                offset = (day - int(frame.time[0])) // 3600
                length = min(24, len(values) - offset)
                if length <= 0:
                    continue
                x = np.frombuffer(zlib.decompress(payload), dtype="<f4").reshape(288, len(FIELDS))
                values[offset : offset + length, j] = summarize(x)[0][:length, 3:5]
                hashes.append(h)
    stamp.extend(hashes)


def coverage(p, when, first_cutoff, history):
    matrix = np.full((*p.open.shape, 2), np.nan)
    receipts = []
    initial = timestamp("2026-12-01")
    transition = timestamp("2026-12-25")
    cutoff = timestamp("2026-12-26")
    cache_window(p, DB, initial, transition, matrix, receipts)
    cache_window(p, D / "sample.sqlite3", transition, cutoff, matrix, receipts)
    snapshots = {}
    revisions = []
    for t in history:
        folder = OBS / str(t)
        evidence = read(folder / "issued.json")
        assert evidence["time"] == t and evidence["issued_ms"] < 1000 * t and t <= when
        identity = digest(folder / "issued.json")
        receipt = folder / "receipt.json"
        if receipt.exists():
            log = read(receipt)
            assert log["sha256"] == identity and log["received"] < t * 1000
        snapshots[str(t)] = identity
        for j, symbol in enumerate(p.symbols):
            name = symbol + ".json"
            assert digest(folder / name) == evidence["sha256"][name]
            item = read(folder / name)
            begin = item["first"]
            end = item["until"]
            assert item["asof_ms"] <= evidence["issued_ms"] and begin < end == t - 3600
            fields = align(item["position"], begin, end).reshape(-1, 12, len(FIELDS))
            present = np.isfinite(fields) & (fields > 0)
            counts = present.sum(1)
            raw = np.log(np.where(present, fields, 1.0)).sum(1) / np.maximum(counts, 1)
            raw[counts < 8] = np.nan
            for n, h in enumerate(range(begin, end, 3600)):
                if h < cutoff:
                    continue
                k = (h - int(p.time[0])) // 3600
                assert int(p.time[k]) == h
                part = matrix[k, j]
                changed = raw[n, 3:5]
                if np.isfinite(part).all():
                    if not np.allclose(part, changed, rtol=1.0e-7, atol=1.0e-8):
                        revisions.append([symbol, utc(h), int(t)])
                else:
                    matrix[k, j] = changed
    after = np.isfinite(matrix).all(2)[first_cutoff:]
    assert (after.sum(1) >= 16).all() and after[-1].all()
    return matrix[:, :, 0] - matrix[:, :, 1], dict(
        archives=receipts,
        prior_readings_retained=revisions,
        inputs=snapshots,
        hours=len(after),
        coverage=int(after.sum()),
        possible=int(after.size),
    )


def adjusted(view, pairs):
    p = view.panel
    z = np.log(p.close)
    risk = volatility(changes(z, 1), 144)
    trend = changes(z, 336) / (risk * np.sqrt(336))
    carry = 0.35 * normalized(ema(-p.funding / p.open, 336))
    premium = 0.25 * relative(pairs, view.live)
    raw = trend + carry
    rank = raw + np.where(trend * carry < 0.0, 0.0, premium)
    return weights(raw, 1, "both", 2), weights(rank, 1, "both", 2)


def source_view(state, spec, boundary):
    opening = timestamp(spec["asof"]) - 40 * 86400
    end = boundary - 3600
    symbols = spec["symbols"]
    p = load_panel(state, "1h", opening, end, universe=symbols)
    assert p.time[-1] == boundary - 7200
    offset = 200 * 86400
    btc = load_panel(
        state, "1h", opening - offset, end - offset, universe=["BTCUSDT"], required_funding=False
    ).close[:, 0]
    v = from_frame(p, read(state / "quotes.json")["rules"])
    return v, btc


def trades(spec, models, view, reference, t, history):
    p = view.panel
    anchor = spec["forecast_start"]
    first = (anchor - int(p.time[0])) // 3600
    controls = {
        name: decide(view, models[name], anchor, t, reference if "market_cycle" in models[name] else None)
        for name in (*CLASSIC, REFERENCE)
    }
    template = controls[REFERENCE]
    root = models[REFERENCE]
    assert root["market_cycle"]["days"] == 200 and root["lag_hours"] == 1
    early = first - 44
    factors_now, record = coverage(p, t, early, history)
    prior_neutral, fresh = adjusted(view, factors_now)
    features = factors(p)
    original = signals(features, root["neutral"])
    np.testing.assert_array_equal(prior_neutral, original)
    cfg = scored(p, root, anchor, 1)
    m = TradingMonth(
        anchor,
        t,
        view,
        first,
        {GROUP: cfg},
        {},
        fitted_inputs(p, root["regressor"]),
        {GROUP: reference},
        {GROUP: bear_portfolio(features, root["market_cycle"])},
        {GROUP: original},
        {},
    )
    base = {k: allocation(m, fresh, 0, k, 1)[1][-1] for k in (0, 1, 5)}
    np.testing.assert_allclose(list(template["weights"].values()), base[0], rtol=0.0, atol=1.0e-11)
    breadth = float(np.mean(p.close[-1] > p.close[-25]))
    j = p.symbols.index("BTCUSDT")
    rising = bool(p.close[-1, j] > p.close[-169, j])
    contraction = bool(breadth >= 0.80 and rising and base[1].sum() < -0.05)
    details = {}
    for version, label in CONFIG.items():
        index = 5 if version == 6 else 1
        change = (
            0.5 if version == 3 or version == 7 and contraction else 1.0 / 3 if version in (5, 6) else 1.0
        )
        w = base[0] + change * (base[index] - base[0])
        assert np.isfinite(w).all() and abs(w).sum() <= 1.0000001 and abs(w).max() <= 0.25000001
        controls[label] = dict(
            template,
            weights=dict(zip(p.symbols, w.tolist())),
            factor=version,
            influence=change,
            trigger=contraction,
        )
        details[label] = dict(variant=version, amount=change, turnover=float(abs(w - base[0]).sum()))
    record.update(
        dict(
            start=anchor,
            market_cutoff=int(p.time[-1]) + 3600,
            breadth=breadth,
            week_up=rising,
            trigger=contraction,
            factors=details,
            ref=GROUP,
        )
    )
    return controls, record


def direct(spec, t, first, market, output):
    names = spec["symbols"]
    path = OBS / str(t)
    selection = source_weights(names, path)
    proof = digest(path / "issued.json")
    with (path / "factors.csv").open(encoding="utf-8-sig") as file:
        readings = {q[2]: dict(large=float(q[9]), accounts=float(q[10])) for q in list(csv.reader(file))[1:]}
    parent = {} if first == t else read(output / "events" / str(t - 3600) / "decision.json")["targets"]
    out = {}
    for name in (*LARGE, *PERM):
        span = LARGE.get(name, 6)
        recheck = (t - first) % (span * 3600) == 0
        if not recheck:
            weights = parent[name]["weights"]
            observed = parent[name]["observed"]
            source = parent[name]["source"]
        else:
            observed = t
            source = proof
            if name in LARGE:
                weights = selection
            else:
                held = dict.fromkeys(names, 0.0) if first == t else parent[name]["weights"]
                large, preference = PERM[name]
                weights = compose(names, readings, large, held, preference)
        assert (
            math.isclose(sum(abs(v) for v in weights.values()), 1.0) and abs(sum(weights.values())) < 1.0e-12
        )
        out[name] = dict(
            market,
            weights=weights,
            reinvest=False,
            observed=observed,
            source=source,
            stride=span,
            due=recheck,
        )
    assert selection == compose(names, readings, True, dict.fromkeys(names, 0.0), 0.0)
    return out


def build(state, spec, models, when, first, output):
    view, ref = source_view(state, spec, when)
    history = list(range(first, when + 1, 3600))
    products, proof = trades(spec, models, view, ref, when, history)
    products.update(direct(spec, when, first, products["rate"], output))
    frame = view.panel
    physical = OBS / str(when)
    compare = {}
    for j, symbol in enumerate(frame.symbols):
        original = read(physical / (symbol + ".json"))
        bars = np.asarray([[a[k] for k in (1, 2, 3, 4, 5, 9)] for a in original["klines"]], dtype=float)
        array = np.column_stack(
            [v[-25:, j] for v in (frame.open, frame.high, frame.low, frame.close, frame.volume, frame.buy)]
        )
        assert np.array_equal(frame.time[-25:] * 1000, np.array([a[0] for a in original["klines"]]))
        np.testing.assert_allclose(array, bars, rtol=1.0e-9, atol=1.0e-9)
        compare[symbol] = float(abs(array - bars).max())
    import hashlib

    proof["verified_klines"] = compare
    proof["panel"] = hashlib.sha256(
        np.stack([frame.open, frame.high, frame.low, frame.close, frame.volume, frame.buy, frame.funding])
        .astype("<f8")
        .tobytes()
    ).hexdigest()
    proof["btc_prior"] = hashlib.sha256(np.asarray(ref, dtype="<f8").tobytes()).hexdigest()
    assert set(products) == set(spec["versions"])
    for name, plan in products.items():
        assert plan["volume"] == products["rate"]["volume"]
        assert math.isfinite(sum(plan["weights"].values()))
        assert plan["due"] == ((when - first) % (plan["stride"] * 3600) == 0), (
            name,
            plan["due"],
            plan["stride"],
        )
    return products, proof


def trial_test(state, at):
    validation = reports()
    source = read(state / "synchronized/trial.json")
    roster = make_models(state)
    assert set(validation) == set(RECORD_FILES) and len(set(RECORD_FILES)) == len(RECORD_FILES)
    spec = dict(source, start=at, versions=dict.fromkeys(roster, ""), forecast_start=at - 24 * 86400)
    selected, rec = build(state, spec, roster, at, at, DEST)
    old = synchronized.targets(
        state, dict(spec, start=spec["forecast_start"]), {s: roster[s] for s in (*CLASSIC, REFERENCE)}, at
    )
    assert all(old[k] == selected[k] for k in old)
    print("实录重演", utc(at), len(roster), rec["coverage"], rec["possible"], rec["factors"], flush=True)
    for name in (
        "positions-6h",
        "positions-12h",
        "positions-24h",
        "relative-ratio-buffer",
        "global-accounts",
        "global-accounts-buffer",
    ):
        print(name, [s for s, w in selected[name]["weights"].items() if w])
    assert selected["positions-6h"]["weights"] == selected["relative-ratio-buffer"]["weights"]
    print("完成", len(old), len(selected), rec["breadth"], rec["trigger"])
    from tempfile import TemporaryDirectory
    from sim.group_ledger import commit

    test = at - 7200
    with TemporaryDirectory() as space:
        directory = Path(space)
        root = directory / "ledger"
        save(directory / "source", roster)
        actual, bounds = cohorts(directory / "source", list(roster), test, at)
        spec = dict(bounds, forecast_start=test - 24 * 86400, delay=5, lead=480, timeout=90)
        initialize(root, directory / "source", spec)
        for boundary in (test, test + 3600, at):
            src = state / "synchronized/events" / str(boundary)
            market = read(src / "market.json")
            order = charges = None
            if boundary < at:
                settled = read(src / "decision.json")
                charges = read(src / "funding.json")
                positions, evidence = build(state, spec, roster, boundary, test, root)
                order = dict(settled, targets=positions, mode="historical-integration")
                assert len(evidence["verified_klines"]) == 20
            else:
                market = dict(market, entries={})
            commit(root, spec, actual, order, market, charges)
        checked = verify(root)
        assert checked["finished"] and checked["hours"] == 2 and len(checked["rows"]) == 18
        print(
            "历史输入与盘口重演",
            checked["hours"],
            len(checked["rows"]),
            sum(r["fills"] for r in checked["rows"]),
        )


def prepare(state, t):
    models, spec = cohort()
    assert START <= t < END and t % 3600 == 0
    d = DEST / "events" / str(t)
    file = d / "decision.json"
    snap = d / "inputs.json"
    lock = DEST / "locks" / f"{t}.json"
    if not file.exists():
        assert t - spec["lead"] <= time.time() < t
        plans, inputs = build(state, spec, models, t, START, DEST)
        due = paper.expected_payments(t, spec["symbols"])
        created = time.time_ns() // 1000000
        assert created < t * 1000
        frozen(snap, inputs)
        frozen(
            file,
            dict(
                boundary=t,
                input_end=t - 3600,
                issued_ms=created,
                due=due,
                targets=plans,
                inputs=digest(snap),
                trial=digest(DEST / "trial.json"),
            ),
        )
    prior = read(file)
    assert prior["inputs"] == digest(snap) and prior["trial"] == digest(DEST / "trial.json")
    if not lock.exists():
        proof = dict(
            stamp=time.time_ns() // 1000000,
            decision=digest(file),
            inputs=digest(snap),
            trial=digest(DEST / "trial.json"),
        )
        assert prior["issued_ms"] <= proof["stamp"] < t * 1000
        frozen(lock, proof)
    ref = read(lock)
    assert ref["decision"] == digest(file) and ref["inputs"] == digest(snap) and ref["stamp"] < t * 1000
    print(
        utc(t),
        len(prior["targets"]),
        sum(r["due"] for r in prior["targets"].values()),
        ref["decision"],
        t - ref["stamp"] / 1000,
    )
    print(read(snap)["factors"])


def observe(state, t):
    models, spec = cohort()
    assert START <= t <= END and t % 3600 == 0
    if t < END:
        file = DEST / "events" / str(t) / "decision.json"
        lock = read(DEST / "locks" / f"{t}.json")
        assert digest(file) == lock["decision"] and 0 < lock["stamp"] < t * 1000
    assert t - 240 <= time.time() < t + 600
    synchronized.observe(state, DEST, models, spec, t)
    current = verify(DEST)
    assert current["through"] == t and current["hours"] == (t - START) // 3600
    best = sorted(current["rows"], key=lambda r: -r["net"])
    print(
        "共同区间",
        utc(t),
        current["hours"],
        sum(float(v["net"]) > 0 for v in best),
        current["finished"],
        flush=True,
    )
    print("状态", digest(DEST / "status.json"), len(best))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("test", "initialize", "decide", "observe"))
    p.add_argument("root", type=Path)
    p.add_argument("when", type=int)
    args = p.parse_args()
    if args.step == "test":
        trial_test(args.root, args.when)
    if args.step == "initialize":
        startup(args.root)
    if args.step == "decide":
        prepare(args.root, args.when)
    if args.step == "observe":
        observe(args.root, args.when)
