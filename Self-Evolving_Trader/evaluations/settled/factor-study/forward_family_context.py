from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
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
    Window,
    blocks,
    coverage,
    decide,
    directions,
    history,
    now,
    prior,
    recent,
    source_view,
    sources,
)
from forward_margin_history import SPEC as FIRST
from pressure_recent_replay import allocation

from sim.family_signal import paired_families
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

FOLDER = HOME / "fresh-families-211"
PLAN = FOLDER.with_suffix(".json")
KEY = "558bb326519d693794b5418a9dd4f00b57dc745a5fd197f1b5acf7e0ce030b9d"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/fresh-families-211")


def resolve(window):
    require(window.t in [SPEC["历史复核"], *SPEC["时点"]] and not SPEC["实盘"], "观察未登记")
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "已登记资料变化",
    )
    require(SPEC["时点"] == FIRST["时点"][1:] and SPEC["主编号"] == 52, "独立观察范围错误")
    return ROOT / str(window.t)


def inputs(window):
    saved = history(window)
    anchor = FIRST["锚点"]
    state = window.path / "cache"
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
    raw = [read(window.path / "raw" / (name + ".json")) for name in NAMES]
    interest, cash = recent(raw, p.close[-count:], window.end)
    combined = np.concatenate([original[2], initial, interest])
    spot = np.concatenate([original[4], volume, cash])
    extra = np.concatenate([initial, interest])
    spread = np.concatenate([pairs, extra[:, :, 3] - extra[:, :, 4]])
    clock = np.arange(BEGIN - 5 * HOUR, window.t + HOUR, HOUR)
    scores = directions(spread, view, btc, prior(DEST, REFERENCE), clock)
    np.testing.assert_allclose(scores[:-n], original[1], atol=1e-8, rtol=0)
    decisions = decide(view, scores, combined, spot, len(clock))
    check, _, _ = allocation((view, scores, combined, None, spot, None, decisions), 52, 0, len(clock) - 5)
    signals, persistent, expansion = paired_families(
        clock, view, combined, spot, decisions, 5, SPEC["主编号"]
    )
    np.testing.assert_array_equal(check, signals[56])
    np.testing.assert_allclose(signals[56][-26:], saved["data"]["targets"], atol=1e-9, rtol=0)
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


def verify(window):
    area = resolve(window)
    packet = read(area / "forecast.json")
    require(
        packet["plan"] == KEY
        and packet["paper"]
        and packet["t"] == window.t
        and packet["source"] == digest(window.path / "history.json")
        and packet["model"] == digest(Path("sim/family_signal.py"))
        and packet["code"] == digest(Path(__file__))
        and packet["series"] == digest(area / "observations.npz"),
        "策略记录不符",
    )
    require(packet["researchOnly"] == (window.t == SPEC["历史复核"]), "历史与前向记录混淆")
    if not packet["researchOnly"]:
        require(packet["known"] < window.t * 1000, "整点前未记录")
    return packet


def prepare(window):
    area = resolve(window)
    retro = window.t == SPEC["历史复核"]
    if not (area / "forecast.json").exists():
        require(retro or now() < window.t * 1000, "计算时段已过")
        reconstructed = inputs(window)
        np.testing.assert_array_equal(reconstructed["inputsTime"][24:], reconstructed["query"])
        if not retro:
            old = Window(SPEC["历史复核"])
            earlier = verify(old)
            with np.load(ROOT / str(old.t) / "observations.npz", allow_pickle=False) as retained:
                length = len(retained["clock"])
                for k in ("clock", "persistent", "expansion"):
                    np.testing.assert_allclose(retained[k], reconstructed[k][:length], rtol=0, atol=1e-8)
            require(earlier["known"] < window.t * 1000, "未核验历史重现")
        area.mkdir(parents=True, exist_ok=True)
        series = area / "observations.npz"
        if not series.exists():
            np.savez_compressed(series, **reconstructed)
        with np.load(series, allow_pickle=False) as current:
            for k, v in reconstructed.items():
                np.testing.assert_array_equal(current[k], v)
        stamp = now()
        require(retro or stamp < window.t * 1000, "未能事前固定原始信号")
        changes = np.max(abs(reconstructed["expansion"] - reconstructed["persistent"]), axis=1) > 1e-8
        packet = {
            "plan": KEY,
            "t": window.t,
            "paper": True,
            "researchOnly": retro,
            "source": digest(window.path / "history.json"),
            "code": digest(Path(__file__)),
            "model": digest(Path("sim/family_signal.py")),
            "series": digest(series),
            "changed": int(changes.sum()),
            "hours": len(changes),
            "known": stamp,
            "weights": {
                "56": reconstructed["expansion"][-1].tolist(),
                "36": reconstructed["persistent"][-1].tolist(),
            },
        }
        frozen(area / "forecast.json", packet)
    info = verify(window)
    print("已固定", info["t"], info["known"], info["hours"], info["changed"], info["researchOnly"])


if __name__ == "__main__":
    prepare(Window(int(sys.argv[1])))
