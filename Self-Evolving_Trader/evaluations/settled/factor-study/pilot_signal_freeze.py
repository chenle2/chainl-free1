from __future__ import annotations
from pathlib import Path
import sys
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from pressure_forward_market import NAMES
from pressure_restart_check import confirm
from pressure_restart_bars import BASE
from pressure_audit import HOME
from pilot_public_book import witness

PLAN = HOME / "pilot-controlled-114.json"
KEY = "31910257aca993275f292d55d454ceb0fa8487594000d60166a545e00ad41278"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/pilot-controlled")


def execute_at(t):
    return SPEC["建仓"] if t == BASE else t + 60 * SPEC["标准偏移"]


def position(t, state):
    from pilot_recent_history import bundle, OLD
    from pressure_recent_sources import BEGIN
    from pressure_recent_replay import allocation
    from pilot_recent_mark import ROOT as RECENT

    values, alerts, blocked, certs, context = bundle(state, t)
    spot, seen = witness(t, False)
    record, current, receipt = confirm(t, False)
    assert abs(values[-1]).max() <= 0.2500001
    assert len(values) == (t - BEGIN) // 3600 + 1
    first = (BASE - BEGIN) // 3600
    cold = allocation(context, 52, first, len(values))[0]
    np.testing.assert_allclose(cold[-1], record["targets"]["52"], atol=1.0e-8, rtol=0.0)
    past = RECENT / "context.npz"
    assert digest(past) == read(RECENT / "proof.json")["files"][past.name]
    with np.load(past, allow_pickle=False) as initial:
        np.testing.assert_allclose(values[: first + 1], initial["weights"], atol=1.0e-8, rtol=0.0)
    prior = read(OLD / "proof.json")
    return dict(
        scores=values[-1].tolist(),
        unavailable=alerts[-1].tolist(),
        excluded=blocked[-1].tolist(),
        warning=record["safety"]["8"]["flag"],
        volume=current["volume"].tolist(),
        watch=receipt,
        basis=certs,
        prior=prior["observations"],
        rules=spot["rules"],
        universe=list(NAMES),
        book=seen,
        history=len(values),
    )


def sealed(t):
    return ROOT / str(t) / "intent.json"


def sign(t, state):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert BASE <= t and t % 3600 == 0 and execute_at(t) <= SPEC["截止"]
    path = sealed(t)
    if not path.exists():
        proposal = position(t, state)
        now = time.time_ns() // 1000000
        assert t * 1000 <= now < execute_at(t) * 1000
        frozen(
            path,
            dict(
                plan=KEY,
                paper=True,
                when=t,
                issued=now,
                action=execute_at(t),
                until=t - 3600,
                program=digest(Path(__file__)),
                data=proposal,
            ),
        )
    data = read(path)
    print("候选锁定", utc(t), utc(data["action"]), digest(path))
    print(
        {
            s: round(w * 23.52, 3)
            for s, w in zip(NAMES, data["data"]["scores"], strict=True)
            if abs(w) * 23.52 >= 2.0
        }
    )


def review(t, write):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    plan = read(sealed(t))
    assert plan["program"] == digest(Path(__file__)) and plan["plan"] == KEY and plan["paper"] is True
    assert plan["when"] == t and plan["action"] == execute_at(t) and plan["until"] == t - 3600
    info = plan["data"]
    frozen_plan, _, ref = confirm(t, False)
    a, registered = witness(t, False)
    assert info["watch"] == ref and info["book"] == registered and info["rules"] == a["rules"]
    assert info["universe"] == list(NAMES) and info["warning"] == frozen_plan["safety"]["8"]["flag"]
    positions = np.array(info["scores"])
    assert (
        np.isfinite(positions).all()
        and abs(positions).sum() <= 1.00000001
        and abs(positions).max() <= 0.25000001
    )
    old = HOME / "account-recent-112/context.npz"
    with np.load(old, allow_pickle=False) as z:
        if t == BASE:
            np.testing.assert_allclose(positions, z["weights"][-1], atol=1.0e-8, rtol=0.0)
    ref_file = sealed(t).with_name("receipt.json")
    if write and not ref_file.exists():
        now = time.time_ns() // 1000000
        assert plan["issued"] <= now < plan["action"] * 1000
        frozen(
            ref_file, dict(plan=KEY, input=digest(sealed(t)), received=now, version=digest(Path(__file__)))
        )
    received = read(ref_file)
    assert (
        received["input"] == digest(sealed(t))
        and plan["issued"] <= received["received"] < plan["action"] * 1000
    )
    print("报价前已校验", digest(ref_file), (plan["action"] * 1000 - received["received"]) / 1000)
    return plan, digest(ref_file)


if __name__ == "__main__":
    sign(int(sys.argv[1]), Path(sys.argv[2]))
