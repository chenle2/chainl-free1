from __future__ import annotations
from pathlib import Path
import time
import sys
import hashlib
import numpy as np
from sim.group_ledger import cohorts, commit, verify, read, frozen, initialize
from sim.model_set import save
from sim.regime_observation import digest
from sim.position_signals import standardized
from sim.basket import utc
from fresh_trial import source_view
from pressure_now import FINISH, source_signals
from pressure_cash_signal import ROOT, SOURCE, START, check
from pressure_conflict import BASE, VALUES, controls
from pressure_capital import rules
from pressure_audit import HOME

FILE = HOME / "forward-02.json"
PLAN = "17c84f0145b6fd5485a1a0901663f0cbe33a2e0ac7b8dbf1e84f06909eead1f3"
FIRST = "5655a8711b9a2d1972329dc2c523eccc694cda6c95de3b3b728d0e0833bed432"
PROFILE = read(FILE)["design"]
CODES = PROFILE["版本"]
SNAP = Path("evaluations/settled/principle-snapshots/pressure-forward-02/principles.json")


def identity():
    assert digest(FILE) == PLAN and all(digest(Path(k)) == v for k, v in read(FILE)["inputs"].items())
    assert PROFILE["开始"] == START and PROFILE["终止"] == FINISH
    assert digest(SOURCE / "trial.json") == FIRST
    assert (
        read(SNAP)["revision"]
        == read(Path("evaluations/settled/principle-snapshots/pressure-forward-01/principles.json"))[
            "revision"
        ]
    )
    fixed = read(SOURCE / "trial.json")
    roster = {}
    for idx in CODES:
        for wealth in (0, 1):
            for phase in range(6):
                base = f"v0-r{wealth}-p{phase}"
                model = SOURCE / base / "model.json"
                assert digest(model) == fixed["versions"][base]
                key = f"s{idx}-r{wealth}-p{phase}"
                original = read(model)
                conf = dict(
                    original["overlay"],
                    index=idx,
                    caption=read(HOME / "relative-21.json")["design"]["名称"][idx],
                    source=PLAN,
                )
                roster[key] = dict(original, overlay=conf, threshold=0.005 if idx == 0 else 0.02)
    return roster


def start():
    assert time.time() < START
    candidates = identity()
    folder = HOME / "models-extra"
    fingerprints = save(folder, candidates)
    models, profile = cohorts(folder, list(candidates), START, FINISH)
    assert models == candidates and fingerprints == profile["versions"] and len(models) == 144
    experiment = dict(
        profile,
        paper=True,
        plan=PLAN,
        prior=FIRST,
        delay=5,
        timeout=90,
        lead=480,
        code=digest(Path(__file__)),
        spot=digest(Path(__file__).with_name("pressure_cash_signal.py")),
        rules=digest(SNAP),
    )
    initialize(ROOT, folder, experiment)
    print("登记", utc(START), utc(FINISH), len(models), digest(ROOT / "trial.json"))


def registered():
    models = identity()
    copies, cfg = cohorts(ROOT, list(models), START, FINISH)
    current = read(ROOT / "trial.json")
    assert current["code"] == digest(Path(__file__)) and current["plan"] == PLAN
    assert current["spot"] == digest(Path(__file__).with_name("pressure_cash_signal.py"))
    assert current["rules"] == digest(SNAP) and current["paper"]
    assert models == copies and all(current[k] == v for k, v in cfg.items())
    return models, current


def new_targets(info, view, t, sector):
    assert t >= START and t < FINISH
    panel = view.panel
    history = np.asarray(info["previous"])
    names = info["symbols"]
    assert names == list(panel.symbols)
    assert history.shape == (6, 20) and panel.time[-1] == t - 7200
    spot, verified = check(t, panel.close[-168:])
    candidates = np.full((174, 20, 6), np.nan)
    candidates[-168:, :, 4] = spot
    prior = np.stack(
        [
            panel.open,
            panel.high,
            panel.low,
            panel.close,
            panel.volume,
            panel.buy,
            panel.funding,
            view.volume,
            view.live,
        ],
        axis=2,
    )
    raw = np.full((964, 20, 15), np.nan)
    raw[:, :, :9] = prior[-964:]
    ratio = np.asarray(info["ratios"])
    raw[-6:, :, 11:14] = ratio
    vals = rules(history, raw, candidates)[BASE, -1, :]
    np.testing.assert_allclose(vals[0], info["targets"][0], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(vals[1], info["targets"][2], atol=1.0e-8, rtol=0.0)
    score = standardized((ratio[-1, :, 1] - ratio[-1, :, 0])[None, :])[0]
    src = ROOT / "events" / str(t - 21600) / "inputs.json"
    old = read(src) if t >= START + 21600 else None
    equations = {}
    for parent, base in enumerate(vals):
        direction = np.sign(base)
        reacts = (direction * score) < -0.75
        beginning = np.full(20, t, dtype=int)
        if old:
            previous = np.asarray(old["equations"][str(parent)]["base"])
            prior_flag = np.asarray(old["equations"][str(parent)]["blocked"])
            prior_time = np.asarray(old["equations"][str(parent)]["since"])
            unchanged = previous * base > 0.0
            reacts = np.where(unchanged, prior_flag, reacts)
            beginning = np.where(unchanged, prior_time, beginning)
        equations[str(parent)] = dict(base=base.tolist(), blocked=reacts.tolist(), since=beginning.tolist())
    result = {}
    for idx in CODES:
        if idx < 6:
            result[str(idx)] = dict(zip(names, vals[idx].tolist(), strict=True))
            continue
        parent, threshold, policy = VALUES[idx - 6]
        assert threshold == 0.75 and 0 <= parent <= 5
        state = equations[str(parent)]
        w = vals[parent][None, :]
        adjustment = np.where(np.asarray(state["blocked"])[None, :], 0.0, w)
        x = controls(w, adjustment, policy)[0]
        assert np.isfinite(x).all() and abs(x).max() <= 0.25000001 and abs(x).sum() <= 1.0000001
        result[str(idx)] = dict(zip(names, x.tolist(), strict=True))
    overlap = int(np.isfinite(spot).all(0).sum())
    return dict(
        boundary=t,
        cutoff=t - 3600,
        cash=digest(ROOT / "observations" / str(t) / "observed.json"),
        available=overlap,
        samples=verified["received"],
        symbols=names,
        rank=score.tolist(),
        equations=equations,
        targets=result,
        input_digest=sector,
        prior=digest(src) if old else None,
    )


def seal(state, t):
    manifests, profile = registered()
    assert START <= t < FINISH and t - 480 <= time.time() < t
    out = ROOT / "events" / str(t)
    dest = out / "decision.json"
    current = out / "inputs.json"
    lock = ROOT / "locks" / f"{t}.json"
    if not dest.exists():
        important = SOURCE / "events" / str(t)
        price = read(important / "inputs.json")
        decision = read(important / "decision.json")
        evidence = read(SOURCE / "witness" / f"{t}.json")
        assert evidence["plan"] == digest(important / "decision.json")
        assert decision["inputs"] == digest(important / "inputs.json") and decision["trial"] == FIRST
        view, _ = source_view(state, read(SOURCE / "trial.json"), t)
        p = view.panel
        actual = np.stack([p.open, p.high, p.low, p.close, p.volume, p.buy, p.funding]).astype("<f8")
        assert hashlib.sha256(actual.tobytes()).hexdigest() == price["panel"]
        info = new_targets(price, view, t, decision["inputs"])
        orders = {}
        for key, config in manifests.items():
            spec = config["overlay"]
            phase = spec["phase"]
            idx = spec["index"]
            base = decision["targets"][f"v0-r{int(config['reinvest'])}-p{phase}"]
            orders[key] = dict(
                base,
                weights=info["targets"][str(idx)],
                threshold=config["threshold"],
                due=phase == (t - START) // 3600 % 6,
                reinvest=config["reinvest"],
            )
        assert sum(q["due"] for q in orders.values()) == 24
        now = time.time_ns() // 1000000
        assert decision["issued_ms"] <= evidence["received"] <= now < t * 1000 and info["samples"] <= now
        frozen(current, info)
        frozen(
            dest,
            dict(
                boundary=t,
                input_end=t - 3600,
                issued_ms=now,
                targets=orders,
                due=decision["due"],
                inputs=digest(current),
                trial=digest(ROOT / "trial.json"),
            ),
        )
    if not lock.exists():
        now = time.time_ns() // 1000000
        assert read(dest)["issued_ms"] <= now < t * 1000
        frozen(
            lock, dict(time=now, items=digest(current), plan=digest(dest), trial=digest(ROOT / "trial.json"))
        )
    assert read(lock)["plan"] == digest(dest) and read(lock)["time"] < t * 1000
    print(utc(t), read(current)["available"], digest(dest), t - read(lock)["time"] / 1000)


def settle(t):
    models, profile = registered()
    assert START <= t <= FINISH
    event = SOURCE / "events" / str(t)
    before = read(event / "market.json")
    assert read(SOURCE / "status.json")["through"] >= t
    signal = None
    payment = None
    if t != FINISH:
        witness = read(ROOT / "witness" / f"{t}.json")
        signal = read(ROOT / "events" / str(t) / "decision.json")
        payment = read(event / "funding.json")
        assert witness["decision"] == digest(ROOT / "events" / str(t) / "decision.json")
        assert signal["issued_ms"] <= witness["received"] < t * 1000
    status = commit(ROOT, profile, models, signal, before, payment)
    assert status == verify(ROOT)
    print(
        "已核对",
        utc(t),
        len(status["rows"]),
        status["hours"],
        sum(q["fills"] for q in status["rows"]),
        digest(ROOT / "status.json"),
    )


def trial(state, t):
    fresh, template = source_signals(state, t)
    view, _ = source_view(state, read(SOURCE / "trial.json"), t)
    result = new_targets(fresh, view, t, None)
    print(result["available"], len(result["targets"]), template["stride"], sorted(result["targets"]))


if __name__ == "__main__":
    mode = sys.argv[1]
    folder = Path(sys.argv[2])
    when = int(sys.argv[3])
    if mode == "start":
        start()
    elif mode == "test":
        trial(folder, when)
    elif mode == "seal":
        seal(folder, when)
    elif mode == "settle":
        settle(when)
    else:
        raise ValueError(mode)
