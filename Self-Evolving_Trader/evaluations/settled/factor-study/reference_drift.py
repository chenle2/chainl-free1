from pathlib import Path
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sim.relative_share import allocation as adjustment, relative_score
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.directional import hold
from sim.engine import ExecutionCosts
from sim.rate_fit import simulate
from sim.rate_audit import write_csv
from sim.ridge_signal import protected
from reserved_factors import GROUP, apply_switch
from mixed_positions import data
from family_review import CASES, ROOT

PROTOCOL = "2fa5f685d4d5ef45a5e06574c98e24184296a9cb140cf4deb914f4ea1c76c652"
HOME = ROOT / "reference-clock"


def legs(mo, signals, offset, alternate):
    view = mo.view
    panel = view.panel
    params = mo.models[GROUP]
    neutral = mo.neutral[GROUP]
    first = mo.initial + offset
    raw = protected(mo.inputs, first, 1, params["spec"]["members"][0])
    w = signals if alternate else neutral
    parts = apply_switch(
        panel, raw, 6, first, 1, params, mo.previous[GROUP], mo.alternative[GROUP], w, neutral
    )
    assert parts[1] == 6 and params["neutral"]["stride"] == 48
    assert "short" not in params["relative_share"]
    return parts[0], first


def estimated(mo, raw, origin):
    view = mo.view
    params = mo.models[GROUP]
    neutral = mo.neutral[GROUP]
    settings = params["relative_share"]
    capital = params["capital"]
    ref = hold(neutral, origin, 1, 48)

    def backtest(w, cadence):
        values = np.zeros(len(ref))
        values[origin:] = simulate(
            view,
            w,
            origin,
            cadence,
            capital,
            capital,
            ExecutionCosts(**params["scenario"]["costs"]),
            1,
            params["threshold"],
        )[0]
        return values

    current = backtest(raw, 6)
    other = backtest(ref, 48)
    score = np.zeros(len(ref))
    score[origin:] = relative_score(
        current[origin:], other[origin:], settings["hours"], settings["minimum_risk"]
    )
    final, main, _, _ = adjustment(view, raw, 6, origin, 1, params, mo.inputs, neutral)
    np.testing.assert_allclose(main, hold(score, origin, 1, 6), atol=1.0e-9, rtol=0)
    return raw, ref, current, other, main, final


def counts(a, b, ix):
    left, right = a[ix], b[ix]
    delta = abs(left - right)
    if delta.ndim == 2:
        delta = delta.sum(1)
    return int(np.sum(delta > 1.0e-8)), float(delta.max())


def analyze(job):
    y, o = job
    _, _, months, _, _, _, signals = data(y, bool(o))
    results = []
    for mo in months:
        panel = mo.view.panel
        for phase in range(72):
            for alt in (False, True):
                legs_for = []
                for plus in (0, 72, 144):
                    raw, origin = legs(mo, signals[mo.start], phase + plus, alt)
                    legs_for.append(estimated(mo, raw, origin))
                left = legs_for[0]
                for plus, right in zip((72, 144), legs_for[1:], strict=True):
                    start = mo.initial + phase + plus
                    events = np.arange(start + 144 - 2, len(panel.time) - 2, 6)
                    floor = start + 96
                    after = events[events >= floor + 72]
                    assert after.size > 0 and events[0] - 72 >= start + 66
                    comparison = [counts(a, b, events) for a, b in zip(left, right, strict=True)]
                    history = np.unique((events[:, None] - np.arange(72)).ravel())
                    flows = [counts(left[i], right[i], history) for i in (2, 3)]
                    if plus == 144:
                        reset_a = estimated(mo, left[0], floor)
                        reset_b = estimated(mo, right[0], floor)
                        common_weights = counts(reset_a[-1], reset_b[-1], after)
                        same_score = counts(reset_a[4], reset_b[4], after)
                        same_primary = counts(reset_a[2], reset_b[2], history[history >= floor])
                        same_hedge = counts(reset_a[3], reset_b[3], history[history >= floor])
                        reset = [
                            len(after),
                            counts(left[-1], right[-1], after)[0],
                            same_primary[0],
                            same_hedge[0],
                            same_score[0],
                            common_weights[0],
                            common_weights[1],
                        ]
                    else:
                        reset = [None] * 7
                    live = mo.view.live[events]
                    identical_positions = (abs(left[0][events] - right[0][events]).sum(1) <= 1.0e-8) & (
                        abs(left[1][events] - right[1][events]).sum(1) <= 1.0e-8
                    )
                    final_diff = abs(left[-1][events] - right[-1][events]).sum(1) > 1.0e-8
                    results.append(
                        [
                            y,
                            o,
                            utc(mo.start),
                            phase,
                            int(alt),
                            plus,
                            len(events),
                            comparison[0][0],
                            comparison[1][0],
                            comparison[4][0],
                            comparison[5][0],
                            int(np.sum(identical_positions & final_diff)),
                            len(history),
                            flows[0][0],
                            flows[1][0],
                            comparison[5][1],
                            *reset,
                            int(live.sum()),
                        ]
                    )
        print(job, utc(mo.start), len(results), flush=True)
    file = HOME / f"ledger-{y}-{o}.csv"
    header = "年 剔除LAB 月 起点 启用信号 间隔 共同调仓 基础权重不同 参照权重不同 评分不同 最终不同 同仓异决 时间样本 基础损益不同 参照损益不同 最大变化 重置后时点 重置前差异 固定起点基础损益不同 固定起点参照损益不同 固定起点评分不同 固定起点权重不同 固定起点最大差异 活跃数"
    assert len(results) == 12 * 72 * 2 * 2 and all(len(row) == len(header.split()) for row in results)
    write_csv(file, header.split(), results)
    stamp = digest(file)
    frozen(
        file.with_suffix(".json"),
        dict(plan=PROTOCOL, script=digest(Path(__file__)), rows=len(results), file=stamp),
    )
    return (
        y,
        o,
        len(results),
        sum(r[10] for r in results if r[5] == 144),
        sum(r[21] for r in results if r[5] == 144),
    )


def main(n):
    plan = ROOT / "complete-anchors.json"
    assert digest(plan) == PROTOCOL and all(digest(ROOT / k) == v for k, v in read(plan)["sources"].items())
    HOME.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(analyze, CASES)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
