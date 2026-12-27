from __future__ import annotations
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
from family_review import CASES, SOURCE, ROOT
from mixed_positions import data, guard_plan
from reference_drift import legs
from reserved_factors import GROUP, verify
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.relative_share import allocation
from sim.basket import utc
from sim.rate_audit import write_csv

HOME = ROOT / "score-inputs"
POLICY = "a1aa995d548a5652700a6481653809feee97ce0ed08589fd2b64afa813a770ff"
DELAYS = (None, 96, 0, 192, 336)
NAMES = ("原参照账户", "提前96小时", "按评分所需最短历史", "提前192小时", "提前336小时")
GROUPS = ("base-relative", "regime-half")


def adjusted(mo, raw, origin, indices):
    params = mo.models[GROUP]
    assert params["neutral"]["stride"] == 48 and params["relative_share"]["hours"] == 72
    assert "short" not in params["relative_share"]
    neutral = mo.neutral[GROUP]
    full = mo.view
    p = full.panel

    def calculate(first, view):
        end = len(view.panel.time)
        return allocation(view, raw[:end], 6, first, 1, params, None, neutral[:end])[0]

    base = calculate(origin, full)
    scores = np.broadcast_to(base, (len(DELAYS), *base.shape)).copy()
    anchors = np.full((len(DELAYS), len(indices)), origin, dtype=np.int64)
    for j, warm in enumerate(DELAYS[1:], 1):
        start = origin + 48 * np.maximum(0, (indices - 71 - warm - origin) // 48)
        anchors[j] = start
        assert np.all((start == origin) | (start <= indices - 71 - warm))
    checks = 0
    point = indices[len(indices) * 3 // 4]
    for time in np.unique(anchors):
        if time == origin:
            values = base
        else:
            values = calculate(time, full)
        uses = anchors == time
        for j in range(len(DELAYS)):
            stamps = indices[uses[j]]
            scores[j, stamps] = values[stamps]
        if time in anchors[:, len(indices) * 3 // 4]:
            limit = int(point) + 1
            cut = replace(
                full,
                panel=p.cut(p.time[0], p.time[point] + 3600),
                volume=full.volume[:limit],
                live=full.live[:limit],
            )
            verify_step = calculate(time, cut)
            np.testing.assert_allclose(verify_step[-1], values[point], atol=1.0e-8, rtol=0)
            checks += 1
    return scores, anchors, checks


def exposures(mo, signal, phase):
    panel = mo.view.panel
    start = mo.initial + phase
    indices = np.arange(start - 2, len(panel.time) - 2, 6)
    operands = []
    dates = None
    checked = 0
    for alternative in (False, True):
        core, origin = legs(mo, signal, phase, alternative)
        assert origin == start
        forecast, anchors, count = adjusted(mo, core, start, indices)
        if dates is not None:
            np.testing.assert_array_equal(dates, anchors)
        dates = anchors
        checked += count
        operands.append(forecast)
    stack = []
    for j in range(len(DELAYS)):
        pair = {k: (panel.symbols, operands[k][j], 6) for k in range(2)}
        new = guard_plan(mo, phase, pair, 7)[0][1]
        stack.append(np.stack([operands[0][j][indices], new[indices]]))
    return np.stack(stack), dates, indices, checked


def run(job):
    year, o = job
    _, _, months, start, end, _, inputs = data(year, bool(o))
    stamp = f"{year}-{o}"
    prior = ROOT / "strategy-routing" / (stamp + ".npz")
    assert digest(prior) == read(prior.with_suffix(".json"))["sha"]
    with np.load(prior, allow_pickle=False) as raw:
        baseline = raw["targets"][:, 0]
        times = raw["clock"]
    assert np.array_equal(np.arange(start, end, 3600), times)
    result = np.zeros((len(DELAYS), 2, len(times), 20))
    proofs = []
    for mo in months:
        signal = inputs[mo.start]
        for phase in range(6):
            main, origins, indices, primary = exposures(mo, signal, phase)
            other, dates, late, controls = exposures(mo, signal, phase + 144)
            np.testing.assert_array_equal(indices[24:], late)
            slots = indices + 2 - mo.initial + (mo.start - start) // 3600
            np.testing.assert_array_equal(times[slots], mo.view.panel.time[indices] + 7200)
            result[:, :, slots] = main
            np.testing.assert_allclose(main[0, 1], baseline[slots], atol=1.0e-9, rtol=0)
            for j in range(len(DELAYS)):
                after = late >= mo.initial + phase + 144 + 144
                same = (origins[j, 24:] == dates[j]) & (dates[j] >= mo.initial + phase + 144 + 72)
                for role in (0, 1):
                    delta = abs(main[j, role, 24:] - other[j, role]).sum(1)
                    diff = abs(main[0, role] - main[j, role]).sum(1)
                    if same.any():
                        assert delta[same].max() < 1.0e-7
                    proofs.append(
                        [
                            year,
                            o,
                            utc(mo.start),
                            phase,
                            j,
                            GROUPS[role],
                            len(indices),
                            int(after.sum()),
                            int((delta[after] > 1.0e-8).sum()),
                            int(same.sum()),
                            int((delta[same] > 1.0e-8).sum()),
                            int((diff > 1.0e-8).sum()),
                            float(diff.mean()),
                            primary + controls,
                        ]
                    )
        print(job, utc(mo.start), len(proofs), flush=True)
    assert (
        np.isfinite(result).all() and abs(result).sum(3).max() <= 1.000001 and abs(result).max() <= 0.250001
    )
    out = HOME / (stamp + ".npz")
    file = HOME / (stamp + ".csv")
    np.savez_compressed(out, values=result, clock=times)
    write_csv(
        file,
        "年 剔除LAB 月 起点 规则 账户 总决策 预热后时点 预热后差异 相同初始条件数 同状态差异 权重变化次数 平均权重变化 截断检查".split(),
        proofs,
    )
    frozen(
        HOME / (stamp + ".json"),
        dict(
            plan=POLICY,
            source=digest(Path(__file__)),
            upstream=digest(SOURCE / "reference_drift.py"),
            sha=digest(out),
            check=digest(file),
            history=digest(prior),
        ),
    )
    return job, len(proofs), sum(r[10] for r in proofs)


def main(n):
    verify()
    rule = ROOT / "scoring-window.json"
    assert digest(rule) == POLICY and all(digest(ROOT / k) == v for k, v in read(rule)["sources"].items())
    HOME.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(run, CASES)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
