from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_router import BLOCKS, NAMES, TARGET
from pilot_conditional_fills import (
    CONFIGS,
    DATE,
    INPUTS,
    STARTS,
    conditions,
    fresh,
    profile,
    startup,
)
from pilot_conditional_fills import SPEC as RETRY
from pilot_continuous_capital import schedule
from pilot_opposing_pressure import CONTEXT
from pressure_audit import HOME

from sim.conditional_fills import run_session
from sim.entry_timing import NAMES as FEATURES
from sim.entry_timing import SUMMARY, input_table, summarize
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.reference_selection import routed_signals
from sim.regime_observation import digest

OUTPUT = HOME / "entry-timing-labels-224"
PLAN = OUTPUT.with_suffix(".json")
KEY = "15f68c92b817d6c6398d6c86ec32958e6da9945f27fc9c80d9568e54a8fa1b7c"
SPEC = read(PLAN)["design"]
BOOKS = {}
FEATURE = {}
FIRST = {}
POLICY = {}
FOCUS = {}
ACTIVE = {}
CALENDAR = {}
ENABLED = np.ones(2, dtype=np.bool_)


def market_positions(key, s):
    path = CONTEXT / f"{key[0]}-{key[1]}.npz"
    require(digest(path) == read(CONTEXT / "proof.json")["files"][path.name], "持仓资料不一致")
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["clock"], s["clock"])
        np.testing.assert_array_equal(f["symbols"], s["symbols"][s["ranges"][:, 0]])
        return f["factors"]


def set_inputs():
    startup()
    for alt, tag, start, stop, _, _ in STARTS:
        if tag != "全程":
            continue
        FIRST[alt] = start
        require(stop - start == len(DATE[alt]) * 24, "交易日长度无效")
        stamps = CONFIGS[alt][start:stop]
        np.testing.assert_array_equal(stamps, DATE[alt][0] + np.arange(len(stamps)) * 3600)
    names = NAMES.index(tuple(SPEC["候选"]))
    factors = {k: market_positions(k, s) for k, s in BLOCKS.items()}
    for e in SPEC["环境"]:
        for b in (0, 1):
            cfg, active = conditions((e, SPEC["维护率"], b, 1, SPEC["持有"], SPEC["复投"], 0))
            lag = int(cfg[8])
            require(
                lag == SPEC["时点"][e]
                and cfg[0] == SPEC["本金"]
                and cfg[1] == SPEC["杠杆"]
                and cfg[2] == SPEC["倍数"],
                "候选资金或执行参数变化",
            )
            POLICY[e, b] = (cfg, profile(cfg, SPEC["持有"], RETRY["规则"][0], 2))
            for key, s in BLOCKS.items():
                alt = key[1]
                first = DATE[alt]
                codes = np.full(len(first), names, dtype=np.int64)
                raw = routed_signals(s["clock"], first, codes, TARGET[alt, b][:, e], SPEC["偏移"])
                original = INPUTS[lag, 200, key]
                days = (s["clock"] - first[0]) // 86400
                valid = (days >= 0) & (days < len(first))
                live = np.zeros(len(days), bool)
                live[valid] = active[alt][days[valid]]
                np.testing.assert_array_equal(np.where(live[:, None], raw, 0), original[6])
                matrix = input_table(s["clock"], raw, s["tape"], s["mark"], factors[key], s["ranges"], SPEC)
                for a, z in s["ranges"]:
                    cut = a + (z - a) // 2
                    if cut <= a:
                        continue
                    prefix = s["tape"][a:cut].copy()
                    marks = s["mark"][a:cut].copy()
                    prefix[-1, SPEC["固定"] :] = np.nan
                    marks[-1, SPEC["固定"] :] = np.nan
                    result = input_table(
                        s["clock"][a:cut],
                        raw[a:cut],
                        prefix,
                        marks,
                        factors[key][a:cut],
                        np.array([[0, cut - a]]),
                        SPEC,
                    )
                    np.testing.assert_array_equal(result, matrix[a:cut])
                BOOKS[e, b, key] = (*original[:6], raw, original[7].copy())
                FEATURE[e, b, key] = matrix
            for alt in (0, 1):
                a = FIRST[alt]
                hours = len(DATE[alt]) * 24
                parts = schedule(alt, a, a + hours)
                decision = np.concatenate([BOOKS[e, b, key][6][l:r] for key, l, r in parts])
                features = np.concatenate([FEATURE[e, b, key][l:r] for key, l, r in parts])
                np.testing.assert_array_equal(decision, TARGET[alt, b][names, e].reshape(-1, 2))
                focus = np.flatnonzero(decision.any(1))
                require(
                    np.all(np.isfinite(features[focus, 0])) and not np.isinf(features).any(), "市场指标异常"
                )
                FOCUS[e, b, alt] = focus
                ACTIVE[e, b, alt] = active[alt]
                CALENDAR[e, b, alt] = (decision, features)


def run_clock(e, b, parts, stamp, wait):
    cfg, calendar = POLICY[e, b]
    state, ledger, log = fresh(SPEC["本金"], 2, True)
    ledger[0, 0] = ledger[0, 17] = SPEC["本金"]
    day = (stamp + SPEC["偏移"]) // 86400
    stats = np.zeros((2, 2), dtype=np.int64)
    for key, left, right in parts:
        source = BOOKS[e, b, key]
        clock = source[0]
        access = source[7]
        cutoff = min(right, left + wait)
        if cutoff > left:
            prior = access[left:cutoff].copy()
            access[left:cutoff] = 0
            wait -= cutoff - left
        try:
            code, h, m = run_session(
                *source, cfg, left, right, state, day, ledger, ENABLED, calendar, log, stats
            )
        finally:
            if cutoff > left:
                access[left:cutoff] = prior
        if code:
            return summarize(ledger, state, log, stamp, code, int(clock[h] + m * 60), 10)
    return summarize(ledger, state, log, stamp, 0, -1, 10)


def calculate(job):
    e, b, alt, start, stop = job
    cfg = FOCUS[e, b, alt]
    focus = cfg[start:stop]
    grid = np.full((len(focus), len(SPEC["等待"]), len(SUMMARY)), np.nan)
    for row, i in enumerate(focus):
        day = int(i // 24)
        if day + SPEC["日终"] > len(DATE[alt]):
            grid[row, :, 0] = 4
            continue
        stamp = int(DATE[alt][day] + (i % 24) * 3600)
        a = int(FIRST[alt] + i)
        z = int(FIRST[alt] + (day + SPEC["日终"]) * 24)
        parts = schedule(alt, a, z)
        for j, wait in enumerate(SPEC["等待"]):
            grid[row, j] = run_clock(e, b, parts, stamp, wait)
        sample = grid[row]
        if sample[0, 0] == 0 and sample[0, 2] == 0:
            require(np.array_equal(sample[0], sample[1], equal_nan=True), "未成交却影响下小时")
        require(not np.any(sample[1:][sample[1:, 0] == 0, 2] > 0), "等待期内出现交易")
    return (e, b, alt), start, grid


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "实验资料差异",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/entry_timing.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "归档结果变化",
        )
        return
    set_inputs()
    jobs = [
        (*k, a, min(a + 1200, len(focus))) for k, focus in FOCUS.items() for a in range(0, len(focus), 1200)
    ]
    first = calculate((*jobs[0][:3], 0, 35))[2]
    ready = time.monotonic()
    print("前缀和原始目标核平", len(jobs), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(calculate, jobs))
    end = time.monotonic()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    files = {}
    checks = []
    for key, focus in FOCUS.items():
        e, b, alt = key
        pieces = [(i, v) for link, i, v in results if link == key]
        curves = np.concatenate([v for _, v in sorted(pieces)])
        if key == jobs[0][:3]:
            np.testing.assert_array_equal(curves[: len(first)], first)
        targets, table = CALENDAR[key]
        stamp = DATE[alt][0] + focus * 3600
        finish = DATE[alt][0] + (focus // 24 + SPEC["日终"]) * 86400
        maturity = finish + 86400 * SPEC["预留"]
        require(
            len(focus) == len(curves) and np.all(np.diff(stamp) > 0) and np.isfinite(curves[:, :, 0]).all(),
            "缺少实验记录",
        )
        valid = (curves[:, :2, 0] == 0).all(1)
        require(
            np.all((finish - stamp >= 25 * 3600) & (finish - stamp <= 48 * 3600))
            and np.isfinite(curves[valid, :2, 9]).all(),
            "到期时间或净额异常",
        )
        p = OUTPUT / f"pair-{e}-{b}-{alt}.npz"
        np.savez_compressed(
            p,
            stamp=stamp,
            finish=finish,
            maturity=maturity,
            active=ACTIVE[key][focus // 24],
            targets=targets[focus],
            x=table[focus],
            y=curves,
        )
        files[p.name] = digest(p)
        checks.append(
            [
                *key,
                len(stamp),
                int(valid.sum()),
                int((valid & (curves[:, 0, 2] > 0)).sum()),
                int((~valid).sum()),
            ]
        )
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "x": FEATURES,
            "y": SUMMARY,
            "checks": checks,
            "prep": ready - start,
            "replay": end - ready,
            "elapsed": time.monotonic() - start,
        },
    )
    print("完成", checks[:2], len(checks), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
