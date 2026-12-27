from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
from sim import paper, synchronized
from sim.basket import utc
from sim.group_ledger import verify, cohorts, read, frozen, initialize
from sim.regime_observation import digest
from sim.model_set import save
from fresh_trial import prior, DEST as PREVIOUS, SIGNED, ANCHOR
from pressure_now import BEGIN, FINISH, POLICY, source_signals

DEST = Path("evaluations/live/pressure")
HOME = Path("evaluations/settled/factor-study/iteration/minute-fills/pressure-gain")
FILE = HOME / "forward-01.json"
PLAN = "65d3eb089860b3b1d8d501d06545c2cf4d5d02f8970bda0664eaef21655efe01"
RULES = Path("evaluations/settled/principle-snapshots/pressure-forward-01/principles.json")
EXPERIMENT = read(FILE)["design"]


def identify():
    assert digest(FILE) == PLAN and BEGIN == EXPERIMENT["开始"] and FINISH == EXPERIMENT["终止"]
    assert all(digest(Path(k)) == v for k, v in read(FILE)["inputs"].items())
    assert read(RULES)["revision"] == "4d4ef9653ff4678e1df24df9d29e04da375cad4321a7f18265f7251405615d70"
    assert read(PREVIOUS / "trial.json")["release"] == SIGNED
    origin = prior(PREVIOUS, "regime-half")
    rates = dict(origin["scenario"]["costs"], commission=7.5, slippage=2.0)
    scenario = dict(origin["scenario"], costs=rates)
    out = {}
    for index, caption in enumerate(EXPERIMENT["模型"]):
        for flag in (0, 1):
            for phase in range(6):
                key = f"v{index}-r{flag}-p{phase}"
                out[key] = dict(
                    origin,
                    scenario=scenario,
                    threshold=EXPERIMENT["阈值"][index],
                    reinvest=bool(flag),
                    overlay=dict(
                        phase=phase, index=index, caption=caption, settings=vars(POLICY), source=PLAN
                    ),
                )
    return out


def register():
    assert time.time() < BEGIN
    models = identify()
    store = HOME / "forward-models"
    versions = save(store, models)
    principal, profile = cohorts(store, list(models), BEGIN, FINISH)
    assert principal == models and profile["versions"] == versions and len(models) == 48
    fixed = dict(
        profile,
        design=PLAN,
        issued=read(FILE)["issued_ms"],
        prior=digest(PREVIOUS / "trial.json"),
        rules=digest(RULES),
        code=digest(Path(__file__)),
        delay=5,
        timeout=90,
        lead=480,
        forecast_start=ANCHOR,
        release=SIGNED,
        paper=True,
    )
    initialize(DEST, store, fixed)
    print(utc(BEGIN), utc(FINISH), len(versions), digest(DEST / "trial.json"))


def group():
    frozen_trial = read(DEST / "trial.json")
    models = identify()
    known, profile = cohorts(DEST, list(models), BEGIN, FINISH)
    assert models == known and all(frozen_trial[k] == v for k, v in profile.items())
    assert frozen_trial["code"] == digest(Path(__file__)) and frozen_trial["design"] == PLAN
    assert frozen_trial["rules"] == digest(RULES) and frozen_trial["paper"]
    return known, frozen_trial


def prepare(root, t, seal):
    models, profile = group()
    assert BEGIN <= t < FINISH and t % 3600 == 0
    folder = DEST / "events" / str(t)
    path = folder / "decision.json"
    inputs = folder / "inputs.json"
    marker = DEST / "locks" / f"{t}.json"
    if not path.exists():
        if seal:
            assert t - profile["lead"] <= time.time() < t
            if t != BEGIN:
                assert read(DEST / "status.json")["through"] == t - 3600
        state, template = source_signals(root, t)
        assert state["market_cutoff"] == t - 3600
        assert state["symbols"] == profile["symbols"] and template["stride"] == 6
        plans = {}
        for key, model in models.items():
            spec = model["overlay"]
            action = (t - BEGIN) // 3600 % 6 == spec["phase"]
            signal = state["targets"][spec["index"]]
            plans[key] = dict(
                template,
                weights=dict(zip(profile["symbols"], signal, strict=True)),
                due=action,
                threshold=model["threshold"],
                reinvest=model["reinvest"],
            )
        assert sum(a["due"] for a in plans.values()) == 8 and np.isfinite(np.asarray(state["targets"])).all()
        due = paper.expected_payments(t, profile["symbols"])
        now = time.time_ns() // 1000000
        print(utc(t), len(plans), len(due), round(t - now / 1000, 3), sum(state["jump"]), flush=True)
        assert now < t * 1000 and state["receipt"]["received"] <= now
        if not seal:
            return
        frozen(inputs, state)
        frozen(
            path,
            dict(
                boundary=t,
                issued_ms=now,
                trial=digest(DEST / "trial.json"),
                input_end=t - 3600,
                due=due,
                targets=plans,
                inputs=digest(inputs),
            ),
        )
    result = read(path)
    assert digest(inputs) == result["inputs"] and digest(DEST / "trial.json") == result["trial"]
    if not marker.exists():
        stamp = time.time_ns() // 1000000
        assert result["issued_ms"] <= stamp < t * 1000
        frozen(
            marker,
            dict(stamp=stamp, plan=digest(path), inputs=digest(inputs), trial=digest(DEST / "trial.json")),
        )
    check = read(marker)
    assert check["plan"] == digest(path) and check["stamp"] < t * 1000
    print("已锁定", t, check["plan"], flush=True)


def observe(state, t):
    models, profile = group()
    assert BEGIN <= t <= FINISH and t % 3600 == 0 and t - 240 <= time.time() < t + 600
    if t != FINISH:
        decision = DEST / "events" / str(t) / "decision.json"
        lock = DEST / "locks" / f"{t}.json"
        receipt = read(DEST / "witness" / f"{t}.json")
        stamp = read(lock)
        assert (
            digest(decision) == stamp["plan"] == receipt["plan"]
            and stamp["stamp"] <= receipt["received"] < t * 1000
        )
    synchronized.observe(state, DEST, models, profile, t)
    result = verify(DEST)
    assert result["through"] == t and len(result["rows"]) == 48
    print(
        "复核完成",
        utc(t),
        result["hours"],
        result["finished"],
        sum(r["net"] > 0 for r in result["rows"]),
        digest(DEST / "status.json"),
    )


if __name__ == "__main__":
    step = sys.argv[1]
    folder = Path(sys.argv[2])
    stamp = int(sys.argv[3])
    if step == "register":
        register()
    elif step == "decide":
        prepare(folder, stamp, True)
    elif step == "test":
        prepare(folder, stamp, False)
    elif step == "settle":
        observe(folder, stamp)
    else:
        raise ValueError(step)
