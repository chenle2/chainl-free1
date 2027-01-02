from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from forward_family_context import ROOT as PRIOR
from forward_margin_history import (
    ANCHOR,
    BASE,
    BEGIN,
    DEST,
    HOME,
    HOUR,
    NAMES,
    PREVIOUS_HOUR,
    REFERENCE,
    STOP,
    TRIGGERS,
    blocks,
    coverage,
    decide,
    directions,
    market_copy,
    now,
    prior,
    source_view,
    sources,
)
from forward_margin_history import ROOT as HISTORY
from forward_margin_history import SPEC as FIRST
from forward_public_inputs import VENUES, limits, request
from pilot_year_end_market import OUTPUT as MARKET
from pilot_year_end_market import hourly
from pressure_recent_replay import allocation

from sim.family_signal import paired_families
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

OUTPUT = HOME / "extended-signals-246"
PLAN = OUTPUT.with_suffix(".json")
KEY = "a82a3aca0e7f15b243896404ca1f434d4c75bad03935c36e3192cee0a7a2c2e8"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/family_signal.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


def inputs(window, archive):
    anchor = FIRST["锚点"]
    state = OUTPUT / "cache"
    original, _ = sources(state, anchor)
    base = original[0].panel
    sample = [STOP + HOUR, *range(BASE, anchor + 1, HOUR)]
    pairs, _ = coverage(base, anchor, (ANCHOR - int(base.time[0])) // HOUR - 44, TRIGGERS + sample)
    view, btc = source_view(state, read(DEST / "trial.json"), window.t)
    p = view.panel
    n = (window.t - anchor) // HOUR
    count = (window.t - PREVIOUS_HOUR) // HOUR
    np.testing.assert_array_equal(p.close[:-n], base.close)
    require(p.time[-1] + HOUR == window.end and tuple(p.symbols) == NAMES, "信号截止时间不一致")
    initial, volume, _ = blocks(PREVIOUS_HOUR, p.close[-n:-count])
    np.testing.assert_array_equal(archive["times"][:count], p.time[-count:])
    np.testing.assert_allclose(archive["prices"][:count], p.close[-count:], rtol=1e-8, atol=1e-9)
    interest, cash = archive["interest"][:count], archive["cash"][:count]
    combined = np.concatenate([original[2], initial, interest])
    spot = np.concatenate([original[4], volume, cash])
    extra = np.concatenate([initial, interest])
    spread = np.concatenate([pairs, extra[:, :, 3] - extra[:, :, 4]])
    clock = np.arange(BEGIN - 5 * HOUR, window.t + HOUR, HOUR)
    scores = directions(spread, view, btc, prior(DEST, REFERENCE), clock)
    np.testing.assert_allclose(scores[:-n], original[1], atol=1e-8, rtol=0)
    decisions = decide(view, scores, combined, spot, len(clock))
    check, _, _ = allocation((view, scores, combined, None, spot, None, decisions), 52, 0, len(clock) - 5)
    signals, persistent, expansion = paired_families(clock, view, combined, spot, decisions, 5, 52)
    np.testing.assert_array_equal(check, signals[56])

    require(len(clock[5:]) == len(check), "输出时间错位")
    return {
        "clock": clock[5:],
        "names": np.array(NAMES),
        "persistent": signals[36],
        "expansion": signals[56],
        "exits36": persistent,
        "exits56": expansion,
        "last": p.close[-len(check) - 24 :],
        "inputsTime": p.time[-len(check) - 24 :],
        "query": clock[5:] - 2 * HOUR,
    }


@dataclass(frozen=True)
class Section:
    t: int
    path: Path

    @property
    def end(self):
        return self.t - HOUR


def validate(original, fresh):
    for k in (
        "clock",
        "names",
        "persistent",
        "expansion",
        "exits36",
        "exits56",
        "last",
        "inputsTime",
        "query",
    ):
        v = original[k]
        u = fresh[k][: len(v)]
        if v.dtype.kind in ("U", "S", "b", "i"):
            np.testing.assert_array_equal(v, u)
        else:
            np.testing.assert_allclose(v, u, rtol=0, atol=1e-9, equal_nan=True)


def main(proxy):
    t = time.monotonic()
    meta = verified()
    if meta is None:
        return
    OUTPUT.mkdir(exist_ok=True, parents=True)
    snapshot = SPEC["旧时点"]
    previous = HISTORY / str(snapshot)
    conf = read(previous / "history.json")
    end = SPEC["时点上限"]
    require(not SPEC["交易"] and conf["issued"] < snapshot * 1000 and end * 1000 <= now(), "历史时点无效")
    current = Section(end + HOUR, OUTPUT)
    proof = read(MARKET / "proof.json")
    require(all(digest(MARKET / name) == v for name, v in proof["archive"].items()), "归档行情发生变化")
    terms = OUTPUT / "terms.json"
    with httpx.Client(proxy=proxy, timeout=9, trust_env=False) as client:
        raw = [hourly(client, n) for n in NAMES]
        if not terms.exists():
            quotes = request(client, VENUES["perp"] + "/exchangeInfo", {})
            identified = {
                s["symbol"]: limits(s)
                for s in quotes["symbols"]
                if s["symbol"] in NAMES and s["status"] == "TRADING"
            }
            frozen(terms, {"received": now(), "terms": identified})
    diff = [k for k in NAMES if read(terms)["terms"].get(k) != conf["terms"].get(k)]
    market_copy(current, previous / "cache", raw)
    with np.load(MARKET / "hourly.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
        np.testing.assert_array_equal(z["names"], NAMES)
    outcome = inputs(current, data)
    with np.load(PRIOR / str(snapshot) / "observations.npz", allow_pickle=False) as old:
        validate(old, outcome)
    partial = Section(SPEC["复核时点"], OUTPUT)
    before = inputs(partial, data)
    validate(before, outcome)
    require(
        np.all(outcome["query"] + 7200 == outcome["clock"]) and outcome["inputsTime"][-1] + 3600 == end,
        "行情时序变化",
    )
    np.savez_compressed(OUTPUT / "observations.npz", **outcome)
    files = {k: digest(OUTPUT / k) for k in ("observations.npz", "terms.json")}
    diff_count = int(np.sum(np.max(abs(outcome["persistent"] - outcome["expansion"]), axis=1) > 1e-8))
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": files,
            "termsChanged": diff,
            "events": len(outcome["clock"]),
            "different": diff_count,
            "elapsed": time.monotonic() - t,
        },
    )
    print("时间扩展", len(outcome["clock"]), diff_count, diff, time.monotonic() - t)


if __name__ == "__main__":
    main(sys.argv[1])
