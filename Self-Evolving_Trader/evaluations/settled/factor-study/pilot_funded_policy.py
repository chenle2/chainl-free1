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
    ROLL,
    STARTS,
    replay,
    score_month,
    score_short,
)
from pilot_entry_policy import (
    EVENTS,
    FULL,
    MASK,
    OLD,
    SHORT,
    TRADES,
    load_controls,
    strategy,
)
from pilot_entry_policy import OUTPUT as PREVIOUS
from pilot_entry_policy import SPEC as ORIGINAL
from pilot_funded_entry import OUTPUT as REFERENCE
from pressure_audit import HOME, tab

from sim.entry_policy import DAY
from sim.feedback import require
from sim.funded_policy import actions, fit_segment, training_targets
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "funded-entry-policy-227"
PLAN = OUTPUT.with_suffix(".json")
KEY = "cb18c0fb35692ad3b8d64609c3053e5cc295f1f988e980ac4112f3e6e7d2e41a"
SPEC = read(PLAN)["design"]


TRAIN = {}
PRIOR_ACTION = {}
COMPARISON = {}


def prepare():
    require(
        all(SPEC[k] == ORIGINAL[k] for k in ("本金", "杠杆", "倍数", "维护率", "复投", "偏移", "持有")),
        "资金或执行条件偏离",
    )
    load_controls()
    for r in tab(PREVIOUS / "accounts.csv").itertuples():
        if r.模式 == 1:
            COMPARISON[r.环境, r.剔除, r.名单, r.起始月] = r
    with np.load(PREVIOUS / "predictions.npz", allow_pickle=False) as f:
        for key, event in EVENTS.items():
            suffix = "-".join(map(str, key))
            np.testing.assert_array_equal(f[f"clock-{suffix}"], event.clock)
            PRIOR_ACTION[key] = f[f"pause-{suffix}"][1]
            with np.load(REFERENCE / f"events-{suffix}.npz", allow_pickle=False) as source:
                TRAIN[key] = training_targets(event, source["clock"], source["ix"], source["effects"])


def predict(job):
    key, begin, end = job
    source = EVENTS[key]
    ix, values, audit = fit_segment(source, *TRAIN[key], begin, end, SPEC)
    recompute = (begin - int(DATE[0][0])) // (SPEC["校准天数"] * DAY) in (10, 28, 44)
    if recompute and len(ix):
        stop = ix[(len(ix) - 1) // 2] + 1
        prefix = source.prefix(stop)
        first, estimate, check = fit_segment(
            prefix, TRAIN[key][0][:stop], TRAIN[key][1][:stop], begin, end, SPEC
        )
        np.testing.assert_array_equal(first, ix[: len(first)])
        np.testing.assert_array_equal(estimate, values[: len(first)])
        np.testing.assert_array_equal(np.array(audit)[:, :6], np.array(check)[:, :6])
    return key, ix, values, audit


def fit_policies(workers):
    first = int(DATE[0][0])
    end = int(DATE[0][-1] + DAY)
    step = DAY * SPEC["校准天数"]
    jobs = [(k, t, min(t + step, end)) for t in range(first, end, step) for k in EVENTS]
    predictions = {k: np.full((len(v.clock), len(SPEC["模型名"])), np.nan) for k, v in EVENTS.items()}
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
        flags = actions(event, predictions[k], PRIOR_ACTION[k], SPEC)
        for n in [len(event.clock) // 3, 2 * len(event.clock) // 3]:
            earlier = actions(event.prefix(n), predictions[k][:n], PRIOR_ACTION[k][:n], SPEC)
            np.testing.assert_array_equal(earlier, flags[:, :n])
        at = (event.clock - first) // 3600
        full = np.zeros((len(flags), len(DATE[a]) * 24), dtype=bool)
        full[:, at] = flags
        MASK[k] = full
        bundles[f"forecast-{e}-{b}-{a}"] = predictions[k]
        bundles[f"pause-{e}-{b}-{a}"] = flags
        bundles[f"clock-{e}-{b}-{a}"] = event.clock
        for i, current in enumerate(flags):
            ready = current & np.isfinite(TRAIN[k][0][:, 0])
            change = TRAIN[k][0][ready, 0]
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
        if mode == 7:
            old = COMPARISON[e, ban, alt, label]
            require(
                code == old.状态 and abs(old.已结净额 - metrics[5]) < 1e-6 and metrics[33] == old.最长双达标,
                "旧的重启决策复现失败",
            )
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
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/funded_policy.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    prepare()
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
        [
            "环境",
            "剔除",
            "名单",
            "模式",
            "禁开时间数",
            "可比较",
            "相关日数",
            "改善",
            "恶化",
            "平均配平权益差",
        ],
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
