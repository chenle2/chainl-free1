from __future__ import annotations
import sys
import time
import hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from sim.basket import utc
from sim.entry_filter import PositionInputs, FlowHistory, EntrySignals, select_month, candidate
from sim.holding_filter import InterestHistory, expansion_rule
from sim.exit_capacity import estimate_capacity, exit_rule
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from microstructure.position_rest import align
from pressure_forward_market import (
    CONFIG,
    KEY,
    FIRST,
    END,
    PRIMARY,
    EXTRA,
    ROOT,
    SIGNAL,
    NAMES,
    verify,
    history,
)
from portfolio_rotation import selected_targets, combine_targets, RiskRule, observe_risk

POLICY = {
    0: RiskRule(6, 0.25, "disabled", 0.0),
    1: RiskRule(24, 0.5, "freeze", 0.0),
    8: RiskRule(6, 0.25, "opening", 0.05),
    11: RiskRule(6, 0.25, "rebound", 0.10),
}
RULES = Path("evaluations/settled/principle-snapshots/shared-paper-53/principles.json")


def matched(t):
    sources = []
    for folder in (PRIMARY, EXTRA):
        bundle = folder / "events" / str(t)
        decision = read(bundle / "decision.json")
        receipt = read(folder / "witness" / f"{t}.json")
        assert digest(bundle / "inputs.json") == decision["inputs"]
        assert receipt["received"] < t * 1000 and decision["issued_ms"] <= receipt["received"]
        assert decision["boundary"] == t and decision["input_end"] == t - 3600
        assert decision["trial"] == digest(folder / "trial.json")
        reference = digest(bundle / "decision.json")
        assert reference in (receipt.get("plan"), receipt.get("decision"))
        sources.append(
            dict(file=reference, inputs=decision["inputs"], witness=digest(folder / "witness" / f"{t}.json"))
        )
    return sources


def daily_interest(t):
    from fresh_trial import OBS

    periods = []
    for symbol in NAMES:
        x = read(OBS / str(t) / (symbol + ".json"))
        ticks = align(x["position"], x["first"], x["until"]).reshape(25, 12, -1)[:, :, 0]
        active = np.isfinite(ticks) & (ticks > 0.0)
        assert np.all(active.sum(1) >= 8)
        periods.append(np.log(np.where(active, ticks, 1.0)).sum(1) / active.sum(1))
    return np.column_stack(periods)


def features(state, t):
    from fresh_trial import source_view
    from pressure_now import rawproof
    from pressure_cash_signal import check

    records = matched(t)
    base = read(PRIMARY / "events" / str(t) / "inputs.json")
    assert base["market_cutoff"] == t - 3600
    v, _ = source_view(state, read(PRIMARY / "trial.json"), t)
    p = v.panel
    assert tuple(p.symbols) == NAMES and p.time[-1] == t - 7200
    raw = np.stack([p.open, p.high, p.low, p.close, p.volume, p.buy, p.funding]).astype("<f8")
    assert hashlib.sha256(raw.tobytes()).hexdigest() == base["panel"]
    ratios, _ = rawproof(p, t)
    np.testing.assert_array_equal(ratios, base["ratios"])
    decisions = np.arange(t - 5 * 3600, t + 1, 3600)
    info = PositionInputs(
        decisions,
        np.asarray(base["previous"]),
        p.time,
        p.close,
        v.live,
        ratios[:, :, 1],
        ratios[:, :, 0],
        ratios[:, :, 2],
    )
    amount, note = check(t, p.close[-168:])
    cash = np.full((174, 20), np.nan)
    bought = cash.copy()
    cash[6:] = amount
    for j, s in enumerate(NAMES):
        rec = read(EXTRA / "observations" / str(t) / (s + ".json"))
        if rec["available"]:
            bought[6:, j] = np.where(
                np.isfinite(amount[:, j]), np.array([float(row[10]) for row in rec["klines"]]), np.nan
            )
    series = FlowHistory(p.time[-174:], p.volume[-174:], p.buy[-174:], cash, bought)
    profile = select_month(info, series, candidate())
    peer = read(EXTRA / "events" / str(t) / "inputs.json")
    np.testing.assert_allclose(profile.position_score[-1], peer["rank"], rtol=0.0, atol=1.0e-10)
    independent = read(PRIMARY / "events" / str(t) / "decision.json")
    baseline = np.asarray(base["previous"])[-1]
    np.testing.assert_array_equal(baseline, base["targets"][0])
    compare = np.array([next(iter(independent["targets"].values()))["volume"][s] for s in NAMES])
    np.testing.assert_allclose(compare, v.volume[-1], atol=1.0e-3, rtol=1.0e-7)
    ticks = np.broadcast_to(p.ticks, p.close.shape)[-1]
    assert (v.live[-1]).all() and np.all(ticks > 0.0) and np.all(v.volume[-1] > 0.0)
    prices = p.close[-25:].copy()
    values = {
        "direction": info.original[-1],
        "proposal": profile.without_filter[-1],
        "score": profile.position_score[-1],
        "crowded": profile.position_warning[-1],
        "opposed": profile.pressure_warning[-1],
        "oi": daily_interest(t),
        "lot": np.stack([v.step, v.minimum, v.min_amount]),
        "volume": v.volume[-1],
        "tick": ticks,
        "prices": prices,
        "volume168": p.volume[-168:],
        "buy168": p.buy[-168:],
        "close168": p.close[-168:],
    }
    assert all(np.isfinite(v).all() for v in values.values())
    return values, records, note["received"]


def history_targets(rows):
    count = len(rows)
    stamps = np.arange(FIRST, FIRST + count * 3600, 3600)
    w = np.stack([row["proposal"] for row in rows])
    score = np.stack([row["score"] for row in rows])
    pos = np.stack([row["crowded"] for row in rows])
    flow = np.stack([row["opposed"] for row in rows])
    initial = np.zeros_like(pos)
    missing = np.full_like(w, np.nan)
    results = EntrySignals(w, w, initial, initial, pos, flow, score, missing, missing, missing, initial)
    first = rows[0]["oi"]
    data = np.vstack([first, *[x["oi"][-1:] for x in rows[1:]]])
    for i, record in enumerate(rows):
        np.testing.assert_allclose(record["oi"][[0, -1]], data[[i, i + 24]], atol=1.0e-8, rtol=0.0)
    obs = InterestHistory(np.arange(stamps[0] - 26 * 3600, stamps[-1] - 3600, 3600), data)
    limits = selected_targets(stamps, results, obs, expansion_rule())
    return {
        0: rows[-1]["direction"],
        2: limits.filtered[-1],
        16: combine_targets(limits.filtered, 6, 2)[-1],
        36: combine_targets(limits.persistent, 6, 2)[-1],
        56: combine_targets(limits.expansion, 6, 2)[-1],
    }, limits


def risk_at(t, prices):
    result = {}
    for name, rule in POLICY.items():
        ticks = np.arange(t - (2 + rule.window) * 3600, t - 3600, 3600)
        event = observe_risk(ticks, prices[-len(ticks) :], t, rule)
        result[str(name)] = dict(
            rule=asdict(rule), flag=event.warning.tolist(), drop=event.drop.tolist(), gap=event.gap.tolist()
        )
    return result


def entries(t, rows):
    targets, states = history_targets(rows)
    risk = risk_at(t, rows[-1]["prices"])
    plans = {}
    age = (t - FIRST) // 3600
    for model, protect, stride, threshold, _ in CONFIG["规则"]:
        values = targets[model]
        assert abs(values).sum() <= 1.00000001 and np.max(abs(values)) <= 0.25000001
        for lag in CONFIG["延迟"]:
            for capital in CONFIG["复投"]:
                for phase in range(stride):
                    name = f"{model}-{protect}-{phase}-{lag}-{capital}"
                    plans[name] = dict(
                        strategy=model,
                        safety=protect,
                        phase=phase,
                        lag=lag,
                        reinvest=capital,
                        stride=stride,
                        due=age % stride == phase,
                        threshold=threshold,
                        weights=values.tolist(),
                    )
    assert len(plans) == 104
    mask = {
        name: getattr(states, name)[-1].tolist() for name in ("blocked", "persistent_exit", "expansion_exit")
    }
    return plans, risk, mask


def capacities(t, row):
    stamps = list(range(SIGNAL, t, 3600))
    raw = np.concatenate([history(s) for s in stamps], axis=0)[-10080:]
    clock = np.arange(t - 169 * 3600, t - 3600, 60)
    assert raw.shape == (len(clock), 20, 8) and len(raw) == 10080
    frame = raw.reshape(168, 60, 20, 8)
    np.testing.assert_allclose(frame[:, -1, :, 3], row["close168"], atol=1.0e-9, rtol=1.0e-8)
    np.testing.assert_allclose(frame[:, :, :, 4:6].sum((1, 3)), row["volume168"], atol=1.0e-5, rtol=1.0e-8)
    np.testing.assert_allclose(frame[:, :, :, 5].sum(1), row["buy168"], atol=1.0e-5, rtol=1.0e-8)
    result = {}
    for delay in CONFIG["延迟"]:
        params = exit_rule(delay, 0.01)
        amount = estimate_capacity(clock, raw[:, :, 4:6], t, row["lot"][0], params)
        result[str(delay)] = amount.tolist()
    return result


def witness(t):
    inputs = ROOT / "plans" / f"{t}.json"
    receipt = read(ROOT / "witness" / f"{t}.json")
    assert (
        receipt["plan"] == digest(inputs)
        and receipt["through"] == t
        and receipt["issued"] <= receipt["received"] < t * 1000
    )
    return digest(ROOT / "witness" / f"{t}.json")


def material(t):
    plan = read(ROOT / "plans" / f"{t}.json")
    assert plan["boundary"] == t and plan["issued"] < t * 1000
    return {k: np.array(v) for k, v in plan["data"].items()}


def previous(t):
    return [material(s) for s in range(FIRST, t, 3600)]


def modules():
    from sim import (
        basket,
        entry_filter,
        exit_capacity,
        holding_filter,
        position_overlay,
        position_signals,
        volume_allocation,
    )

    sources = (
        basket,
        entry_filter,
        exit_capacity,
        holding_filter,
        position_overlay,
        position_signals,
        volume_allocation,
    )
    return {module.__name__: digest(Path(module.__file__)) for module in sources}


def checks():
    verify()
    source = read(ROOT / "trial.json")
    assert (
        source["locked"] == KEY
        and source["registered"] < FIRST * 1000
        and source["snapshot"] == digest(RULES)
    )
    assert all(digest(Path(__file__).parent / k) == v for k, v in source["programs"].items())
    assert source["modules"] == modules() and source["history"] == digest(
        ROOT / "tape" / str(SIGNAL) / "receipt.json"
    )
    return digest(ROOT / "trial.json")


def seal(state, t):
    trial = checks()
    assert FIRST <= t < END and t - 480 <= time.time() < t
    f = ROOT / "plans" / f"{t}.json"
    if not f.exists():
        proof = [witness(s) for s in range(FIRST, t, 3600)]
        row, archives, last = features(state, t)
        rows = [*previous(t), row]
        plans, risk, mask = entries(t, rows)
        depth = capacities(t, row)
        tapes = [digest(ROOT / "tape" / str(s) / "receipt.json") for s in range(SIGNAL, t, 3600)]
        now = time.time_ns() // 1000000
        assert last <= now < t * 1000
        frozen(
            f,
            dict(
                boundary=t,
                issued=now,
                cutoff=t - 3600,
                trial=trial,
                study=KEY,
                archives=archives,
                previous=proof,
                tapes=tapes,
                targets=plans,
                safety=risk,
                signals=mask,
                capacities=depth,
                data={k: v.tolist() for k, v in row.items()},
            ),
        )
    info = read(f)
    assert info["trial"] == trial and info["archives"] == matched(t)
    print("已封存", utc(t), len(info["targets"]), info["issued"], digest(f), flush=True)


def test(state, t):
    verify()
    samples = []
    for s in range(t - 3600, t + 3600, 3600):
        row, proof, stamp = features(state, s)
        assert len(proof) == 2 and stamp < s * 1000
        samples.append(row)
    plans, risk, mask = entries(FIRST + 3600, samples)
    print("历史输入交叉验证", len(plans), len(risk), list(mask), len(samples), flush=True)
    raw = history(SIGNAL)
    start = (len(raw) // 60) - 2
    for slot, row in zip((start - 1, start), samples, strict=True):
        np.testing.assert_allclose(raw[60 * slot + 59, :, 3], row["prices"][-1], atol=1.0e-9, rtol=1.0e-8)
    print("已比对现货合约数据", raw.shape)


if __name__ == "__main__":
    runner = {"test": test, "seal": seal}[sys.argv[1]]
    runner(Path(sys.argv[2]), int(sys.argv[3]))
