from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sklearn
from pilot_cash_router import BLOCKS
from pilot_conditional_fills import (
    COLS,
    CONFIGS,
    DATE,
    HEAD,
    INPUTS,
    ROLL,
    STARTS,
    conditions,
    profile,
    replay,
    score_month,
    score_short,
    startup,
)
from pilot_conditional_fills import SPEC as RETRY
from pilot_entry_timing import OUTPUT as PAIRS
from pilot_opposing_pressure import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.entry_policy import DAY, decisions, timing_events, train_fold
from sim.entry_timing import NAMES, SUMMARY
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "entry-timing-learning-225"
PLAN = OUTPUT.with_suffix(".json")
KEY = "9889eec4f29698da528df81aea2346000a1a547494c833d5737fe82ea173cfbc"
SPEC = read(PLAN)["design"]
EVENTS = {}
MASK = {}
OLD = {}
SHORT = {}
FULL = {}
TRADES = {}


def load_controls():
    startup()
    for row in tab(PRIOR / "accounts.csv").itertuples():
        if not row.模式:
            OLD[row.环境, row.剔除, row.名单, row.起始月] = row
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], np.array([v[:2] for v in ROLL]))
        series = f["grid"]
        for n, (e, b, m) in enumerate(f["jobs"]):
            if not m:
                SHORT[int(e), int(b)] = series[n]
    with (
        np.load(PRIOR / "samples.npz", allow_pickle=False) as f,
        np.load(PRIOR / "trades.npz", allow_pickle=False) as trace,
    ):
        series = f["ledger"]
        for n, (e, b, m, a) in enumerate(f["jobs"]):
            if not m:
                FULL[int(e), int(b), int(a)] = series[n]
                TRADES[int(e), int(b), int(a)] = trace[f"{e}-{b}-0-{a}"]
    proof = read(PAIRS / "proof.json")
    require(tuple(proof["x"]) == NAMES and tuple(proof["y"]) == SUMMARY, "入场字段定义不一致")
    for e in SPEC["环境"]:
        for b in (0, 1):
            for a in (0, 1):
                with np.load(PAIRS / f"pair-{e}-{b}-{a}.npz", allow_pickle=False) as f:
                    EVENTS[e, b, a] = timing_events(f, SPEC)
    require(len(EVENTS) == len(FULL) == len(TRADES) == 8, "账户或样本缺失")


def predict(job):
    key, begin, end = job
    source = EVENTS[key]
    ix, values, audit = train_fold(source, begin, end, SPEC)
    recompute = (begin - int(DATE[0][0])) // (SPEC["校准天数"] * DAY) in (10, 28, 44)
    if recompute and len(ix):
        stop = ix[(len(ix) - 1) // 2] + 1
        prefix = source.prefix(stop)
        first, estimate, check = train_fold(prefix, begin, end, SPEC)
        np.testing.assert_array_equal(first, ix[: len(first)])
        np.testing.assert_array_equal(estimate, values[: len(first)])
        np.testing.assert_array_equal(np.array(audit)[:, :6], np.array(check)[:, :6])
    return key, ix, values, audit


def fit_policies(workers):
    first = int(DATE[0][0])
    end = int(DATE[0][-1] + DAY)
    step = DAY * SPEC["校准天数"]
    jobs = [(k, t, min(t + step, end)) for t in range(first, end, step) for k in EVENTS]
    predictions = {k: np.full((len(v.clock), len(SPEC["模型"])), np.nan) for k, v in EVENTS.items()}
    tested = {k: np.zeros(len(v.clock), dtype=np.int64) for k, v in EVENTS.items()}
    checks = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for k, query, values, rows in pool.map(predict, jobs):
            predictions[k][query] = values
            tested[k][query] += 1
            checks.extend([*k, *row] for row in rows)
    reports = []
    bundles = {}
    for k, event in EVENTS.items():
        e, b, a = k
        require(np.all(tested[k] == 1), "样本遗漏或重复预测")
        flags = decisions(event, predictions[k], SPEC)
        for n in [len(event.clock) // 3, 2 * len(event.clock) // 3]:
            earlier = decisions(event.prefix(n), predictions[k][:n], SPEC)
            np.testing.assert_array_equal(earlier, flags[:, :n])
        at = (event.clock - first) // 3600
        full = np.zeros((len(flags), len(DATE[a]) * 24), dtype=bool)
        full[:, at] = flags
        MASK[k] = full
        bundles[f"forecast-{e}-{b}-{a}"] = predictions[k]
        bundles[f"pause-{e}-{b}-{a}"] = flags
        bundles[f"clock-{e}-{b}-{a}"] = event.clock
        for i, current in enumerate(flags):
            secondary = 2 if i == 5 else 1
            ready = current & (event.outcomes[:, 0, 0] == 0) & (event.outcomes[:, secondary, 0] == 0)
            change = event.outcomes[ready, secondary, 9] - event.outcomes[ready, 0, 9]
            reports.append(
                [
                    *k,
                    i,
                    int(current.sum()),
                    int(ready.sum()),
                    len(np.unique(event.days[ready])),
                    int((change > 1e-7).sum()),
                    int((change < -1e-7).sum()),
                    float(change.mean()) if len(change) else None,
                ]
            )
    for e in SPEC["环境"]:
        for b in (0, 1):
            limit = int(np.searchsorted(CONFIGS[0][CONFIGS[0] >= first], BLOCKS[2026, 0]["clock"][0]))
            np.testing.assert_array_equal(MASK[e, b, 0][:, :limit], MASK[e, b, 1][:, :limit])
    return bundles, checks, reports


def strategy(job):
    e, b, i = job
    cfg, active = conditions((e, SPEC["维护率"], b, 1, SPEC["持有"], SPEC["复投"], 0))
    lag = int(cfg[8])
    require(
        cfg[0] == SPEC["本金"] and cfg[1] == SPEC["杠杆"] and cfg[2] == SPEC["倍数"], "原账户资金参数变化"
    )
    plans = {a: profile(cfg, SPEC["持有"], RETRY["规则"][0], len(DATE[a])) for a in (0, 1)}
    for key in BLOCKS:
        alt = key[1]
        slot = (lag, 200, key)
        data = INPUTS[slot]
        stamps = data[0]
        loc = (stamps - DATE[alt][0]) // 3600
        valid = np.flatnonzero((loc >= 0) & (loc < len(DATE[alt]) * 24))
        positions = valid[MASK[e, b, alt][i, loc[valid]]]
        require(
            np.all(data[6][positions].any(1)) and np.all(active[alt][loc[positions] // 24]),
            "无交易意向或停开日误拦截",
        )
        permit = data[7].copy()
        permit[positions] = 0
        permit.setflags(write=False)
        INPUTS[slot] = (*data[:7], permit)
    return cfg, active, plans


def run(job):
    e, ban, mode = job
    cfg, active, policies = strategy(job)
    records = []
    samples = []
    trades = {}
    for alt, label, a, b, parts, months in STARTS:
        full = label == "全程"
        code, stamp, ledger, state, trace, _ = replay(cfg, active, policies, alt, a, b, parts, full)
        metrics, success = score_month(CONFIGS[alt][a], code, stamp, ledger, state, months)
        if not mode:
            old = OLD[e, ban, alt, label]
            require(
                code == old.状态
                and metrics[2] == old.结清天数
                and metrics[33] == old.最长双达标
                and abs(old.已结净额 - metrics[5]) < 1e-6,
                "原账户未复现",
            )
            if full:
                np.testing.assert_array_equal(ledger, FULL[e, ban, alt])
                np.testing.assert_array_equal(trace, TRADES[e, ban, alt])
        records.append([*job, alt, label, *metrics])
        if full:
            samples.append(([*job, alt], ledger))
            trades["-".join(map(str, (*job, alt)))] = trace
        if success:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    grid = np.empty((len(ROLL), len(COLS) + 4))
    for i, (_, alt, a, b, parts) in enumerate(ROLL):
        code, stamp, ledger, state, _, _ = replay(cfg, active, policies, alt, a, b, parts, False)
        grid[i] = score_short(code, stamp, ledger, state)
    if not mode:
        np.testing.assert_array_equal(grid, SHORT[e, ban])
    return records, samples, trades, grid


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "实验资料变动",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/entry_policy.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    load_controls()
    trained = time.monotonic()
    bundles, checks, reports = fit_policies(workers)
    learned = time.monotonic()
    print("已核对训练到期时间", len(checks), learned - trained, flush=True)
    jobs = [(e, b, i) for e in SPEC["环境"] for b in (0, 1) for i in range(len(SPEC["信号"]))]
    run(jobs[0])
    ready = time.monotonic()
    print("已核对逐笔基准", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = [v for result in results for v in result[0]]
    samples = [v for result in results for v in result[1]]
    trades = {k: v for result in results for k, v in result[2].items()}
    grid = np.stack([result[3] for result in results])
    head = (
        ["环境", "剔除", "模式", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试"]
    )
    require(
        len(records) == len(jobs) * len(STARTS) and all(len(v) == len(head) for v in records),
        "账户汇总字段不符",
    )
    write_csv(OUTPUT / "accounts.csv", head, records)
    write_csv(
        OUTPUT / "training.csv",
        [
            "环境",
            "剔除",
            "名单",
            "生效",
            "终止",
            "模型",
            "训练样本",
            "训练日数",
            "最后到期",
            "预测样本",
            "已训练",
        ],
        checks,
    )
    write_csv(
        OUTPUT / "actions.csv",
        ["环境", "剔除", "名单", "模式", "禁开时间数", "可比较", "相关日数", "改善", "恶化", "单次平均变化"],
        reports,
    )
    np.savez_compressed(OUTPUT / "predictions.npz", **bundles)
    np.savez_compressed(
        OUTPUT / "windows.npz", grid=grid, jobs=np.array(jobs), starts=np.array([r[:2] for r in ROLL])
    )
    np.savez_compressed(
        OUTPUT / "samples.npz",
        ledger=np.stack([r[1] for r in samples]),
        jobs=np.array([r[0] for r in samples]),
    )
    np.savez_compressed(OUTPUT / "trades.npz", **trades)
    files = {
        name: digest(OUTPUT / name)
        for name in (
            "training.csv",
            "actions.csv",
            "accounts.csv",
            "predictions.npz",
            "windows.npz",
            "samples.npz",
            "trades.npz",
        )
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "sklearn": sklearn.__version__,
            "passed": int(grid[:, :, -2].sum()),
            "training": learned - trained,
            "prepare": trained - t,
            "baseline": ready - learned,
            "elapsed": time.monotonic() - t,
        },
    )
    print("完成", len(records), grid.shape, int(grid[:, :, -2].sum()), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
