from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_router import BLOCKS
from pilot_conditional_fills import DATE, INPUTS, STARTS, conditions, fresh, profile
from pilot_conditional_fills import SPEC as RETRY
from pilot_continuous_capital import schedule
from pilot_entry_policy import EVENTS, FULL, TRADES, load_controls
from pilot_entry_policy import OUTPUT as PREVIOUS
from pressure_audit import HOME

from sim.conditional_fills import run_session
from sim.feedback import require
from sim.funded_entry import FIELDS, interval, opening_events, pair_outcomes
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "funded-entry-labels-226"
PLAN = OUTPUT.with_suffix(".json")
KEY = "7a7d8d484a5e02607caedcfb750363b6ed5d346371a0026acba3eab86f9bbbb2"
SPEC = read(PLAN)["design"]
HISTORY = {}
SESSIONS = {}
SOURCES = {}
FIRST = {}
PAUSE = {}


def prepare():
    load_controls()
    for alt, tag, a, _, _, _ in STARTS:
        if tag == "全程":
            FIRST[alt] = a
    with np.load(PREVIOUS / "predictions.npz", allow_pickle=False) as pred:
        for e in SPEC["环境"]:
            for b in (0, 1):
                cfg, active = conditions((e, SPEC["维护率"], b, SPEC["候选"], SPEC["持有"], SPEC["复投"], 0))
                lag = SPEC["入场"][e]
                require(
                    cfg[8] == lag
                    and cfg[0] == SPEC["本金"]
                    and cfg[1] == SPEC["杠杆"]
                    and cfg[2] == SPEC["倍数"],
                    "执行条件变化",
                )
                for k in BLOCKS:
                    src = INPUTS[lag, 200, k]
                    SOURCES[e, b, k] = (*src[:7], src[7].copy())
                for alt in (0, 1):
                    key = (e, b, alt)
                    events = EVENTS[key]
                    np.testing.assert_array_equal(events.clock, pred[f"clock-{e}-{b}-{alt}"])
                    PAUSE[key] = pred[f"pause-{e}-{b}-{alt}"]
                    cutoff, order_count = opening_events(TRADES[key], events.clock, lag)
                    require(events.active[cutoff].all(), "原始开仓发生在暂停日")
                    HISTORY[key] = (cutoff, order_count)
                    SESSIONS[key] = (
                        cfg,
                        active[alt],
                        profile(cfg, SPEC["持有"], RETRY["规则"][0], len(DATE[alt])),
                    )


def replay(key, parts, first, stop, at, restrict):
    e, b, a = key
    cfg, active, plan = SESSIONS[key]
    origin = int((DATE[a][first] + SPEC["偏移"]) // 86400)
    state, ledger, _ = fresh(FULL[key][first, 0], stop - first, False)
    log = np.zeros((512 + 160 * (stop - first), 16))
    stats = np.zeros((stop - first, 2), dtype=np.int64)
    used = 0
    for segment, left, right in parts:
        source = SOURCES[e, b, segment]
        idx = int((at - int(source[0][0])) // 3600)
        blocked = restrict and left <= idx < right
        allow = source[7]
        if blocked:
            require(int(source[0][idx]) == at, "干预时点未对齐")
            old = allow[idx].copy()
            allow[idx] = 0
            used += 1
        try:
            code, h, m = run_session(
                *source,
                cfg,
                left,
                right,
                state,
                origin,
                ledger,
                active[first:stop],
                plan[first:stop],
                log,
                stats,
            )
        finally:
            if blocked:
                allow[idx] = old
        if code:
            require(used == 1 and restrict, "原始持仓无法复现")
            return code, int(source[0][h] + m * 60), ledger, log[log[:, 0] > 0]
    require(used == int(restrict), "同一小时被多次改变")
    return 0, -1, ledger, log[: int(state[7])]


def evaluate(key, i):
    _, _, a = key
    full = FULL[key]
    clock = DATE[a]
    at = int(EVENTS[key].clock[i])
    day = int((at - clock[0]) // 86400)
    first, stop = interval(full, day, SPEC["结果日"])
    parts = schedule(a, FIRST[a] + 24 * first, FIRST[a] + 24 * stop)
    code, _, ref, fills = replay(key, parts, first, stop, at, False)
    require(code == 0, "完整基准出错")
    same = min(stop, day + max(SPEC["结果日"]))
    end = int(clock[0] + same * 86400)
    eps = SPEC["误差"]
    np.testing.assert_allclose(ref[: same - first], full[first:same], rtol=0, atol=eps)
    source = TRADES[key]
    t = source[:, 0]
    expected = source[np.searchsorted(t, clock[first]) : np.searchsorted(t, end)]
    np.testing.assert_allclose(fills[fills[:, 0] < end], expected, rtol=0, atol=eps, equal_nan=True)
    status, failure, days, actions = replay(key, parts, first, stop, at, True)
    require(
        not ((actions[:, 0] >= at) & (actions[:, 0] < at + 3600) & (actions[:, 6] == 0)).any(),
        "暂停后仍有新仓",
    )
    until = at + SPEC["入场"][key[0]] * 60
    np.testing.assert_allclose(
        fills[fills[:, 0] < until], actions[actions[:, 0] < until], rtol=0, atol=eps, equal_nan=True
    )
    require(status == 0 or failure >= until, "仅改变开仓却影响已发生的决策")
    pairs = pair_outcomes(full, days, day, first, stop, status, int(clock[0]), SPEC)
    return [first, day, stop, status, failure], pairs


def job(args):
    key, a, b = args
    results = [evaluate(key, i) for i in HISTORY[key][0][a:b]]
    return key, a, np.array([v[0] for v in results]), np.stack([v[1] for v in results])


def metrics(key, ids, pairs):
    rows = []
    e, b, a = key
    events = EVENTS[key]
    valid = (events.outcomes[:, :2, 0] == 0).all(1)
    gain = events.outcomes[:, 1, 9] - events.outcomes[:, 0, 9]
    for i, pause in enumerate(PAUSE[key]):
        all_rows = np.ones(len(pause), bool) if not i else pause
        selected = all_rows[ids]
        for n, days in enumerate(SPEC["结果日"]):
            outcome = pairs[:, n]
            complete = (outcome[:, 0] == 0) & selected
            aligned = complete & valid[ids]

            def mean(v):
                return float(v.mean()) if len(v) else None

            rows.append(
                [
                    e,
                    b,
                    a,
                    i,
                    days,
                    int(all_rows.sum()),
                    int((all_rows & valid).sum()),
                    int(selected.sum()),
                    int(complete.sum()),
                    int(aligned.sum()),
                    int(np.unique(events.days[ids[complete]]).size),
                    mean(gain[all_rows & valid]),
                    mean(gain[ids[aligned]]),
                    mean(outcome[complete, 7]),
                    mean(outcome[complete, 8]),
                    mean(outcome[aligned, 9]),
                    int((outcome[complete, 8] > 1e-7).sum()),
                    int((outcome[complete, 8] < -1e-7).sum()),
                    int((complete & (abs(outcome[:, 10] - outcome[:, 11]) > 1e-6)).sum()),
                ]
            )
    return rows


def main(workers):
    now = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "资料变化"
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/funded_entry.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "凭据变化",
        )
        return
    prepare()
    tasks = [
        (key, i, min(i + 48, len(ids))) for key, (ids, _) in HISTORY.items() for i in range(0, len(ids), 48)
    ]
    check = job(tasks[0])
    ready = time.monotonic()
    print("基准核验完成", len(tasks), ready - now, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(job, tasks))
    np.testing.assert_array_equal(results[0][3], check[3])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    files = {}
    rows = []
    for key, (indices, counts) in HISTORY.items():
        parts = sorted((pos, limits, out) for group, pos, limits, out in results if group == key)
        bounds = np.concatenate([v[1] for v in parts])
        effects = np.concatenate([v[2] for v in parts])
        require(len(bounds) == len(effects) == len(indices), "原始开仓样本遗漏")
        path = OUTPUT / ("events-" + "-".join(map(str, key)) + ".npz")
        np.savez_compressed(
            path, ix=indices, counts=counts, windows=bounds, effects=effects, clock=EVENTS[key].clock[indices]
        )
        files[path.name] = digest(path)
        rows.extend(metrics(key, indices, effects))
    report = OUTPUT / "effects.csv"
    head = [
        "环境",
        "剔除",
        "名单",
        "模式",
        "评价日",
        "决策数",
        "原始可比",
        "开仓时点",
        "状态可比",
        "两侧可比",
        "相关日",
        "空仓重启",
        "开仓时重启",
        "开仓时已结",
        "开仓时权益",
        "配平权益",
        "改善",
        "恶化",
        "余仓差异",
    ]
    require(all(len(r) == len(head) for r in rows), "配对核算字段缺失")
    write_csv(report, head, rows)
    files[report.name] = digest(report)
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "fields": FIELDS,
            "preparation": ready - now,
            "elapsed": time.monotonic() - now,
        },
    )
    print("完成", sum(len(v[0]) for v in HISTORY.values()), len(rows), time.monotonic() - now)


if __name__ == "__main__":
    main(int(sys.argv[1]))
