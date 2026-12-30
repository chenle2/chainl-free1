from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_router import LABELS, NAMES
from pilot_conditional_fills import (
    COLS,
    CONFIGS,
    DATE,
    HEAD,
    ROLL,
    STARTS,
    conditions,
    profile,
    replay,
    score_month,
    score_short,
    startup,
)
from pilot_conditional_fills import OUTPUT as PREVIOUS
from pilot_conditional_fills import SPEC as RETRY
from pilot_family_capital import OUTPUT as FAMILIES
from pilot_overnight import CANDIDATES, CODES
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.pressure_allocation import scale_plans, size_breaches
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "pressure-sizing-221"
PLAN = OUTPUT.with_suffix(".json")
KEY = "73c2bece4f4fa676d148095cc51a6593e7beb553fdf7790a45dfe779396229c6"
SPEC = read(PLAN)["design"]
SCALE = {}
REGIME = {}
ACTIVE = {}
OLD = {}
SHORT = {}


def prepare():
    startup()
    policies = tab(FAMILIES / "policies.csv")
    for i, candidate in enumerate(CANDIDATES):
        r = policies[policies.方案 == candidate].iloc[0]
        family = NAMES.index((r.基础, r.编号))
        for (alt, ban), (times, data, valid, _, _) in LABELS.items():
            np.testing.assert_array_equal(times[SPEC["前期天数"] :], DATE[alt])
            net = data[family, 1]
            mask = valid[family, 1]
            outcomes = scale_plans(net, mask, SPEC)
            for k in (1, 125, 650, len(DATE[alt]) - 1):
                n = SPEC["前期天数"] + k
                test = scale_plans(net[:n], mask[:n], SPEC)
                np.testing.assert_array_equal(test[0], outcomes[0][:k])
                np.testing.assert_array_equal(test[3], outcomes[3][:, :k])
            key = (i, alt, ban)
            scores, labels, allowed, plans = outcomes
            np.testing.assert_array_equal(allowed, CODES[alt, ban][candidate] >= 0)
            SCALE[key] = plans
            ACTIVE[key] = allowed
            REGIME[key] = np.column_stack([scores, labels])
    for r in tab(PREVIOUS / "accounts.csv").itertuples():
        OLD[r.环境, r.维护率, r.剔除, r.候选, r.隔夜规则, r.复投, r.补单, r.名单, r.起始月] = r
    with np.load(PREVIOUS / "windows.npz", allow_pickle=False) as prior:
        np.testing.assert_array_equal(prior["starts"], np.array([v[:2] for v in ROLL]))
        matrices = prior["grid"]
        for i, job in enumerate(prior["jobs"]):
            SHORT[tuple(job)] = matrices[i]


def base_case(job):
    return job[3:7] == (1, 2, 0.25, 0)


def strategy(job):
    _env, _mm, ban, n, hold, _f, attempt, mode = job
    cfg, active = conditions(job[:7])
    policies = {}
    for alt in (0, 1):
        key = (n, alt, ban)
        np.testing.assert_array_equal(active[alt], ACTIVE[key])
        versions = profile(cfg, hold, RETRY["规则"][attempt], len(DATE[alt]))
        versions[:, 4] = SCALE[key][mode]
        policies[alt] = versions
    return cfg, active, policies


def assess(job):
    cfg, active, policies = strategy(job)
    records = []
    examples = []
    audits = {}
    for alt, label, a, b, parts, months in STARTS:
        log = label == "全程" and base_case(job)
        code, stamp, ledger, state, trace, decision = replay(cfg, active, policies, alt, a, b, parts, log)
        metrics, success = score_month(CONFIGS[alt][a], code, stamp, ledger, state, months)
        if not job[-1] and (*job[:7], alt, label) in OLD:
            old = OLD[(*job[:7], alt, label)]
            require(
                code == old.状态
                and metrics[2] == old.结清天数
                and metrics[33] == old.最长双达标
                and abs(old.已结净额 - metrics[5]) < 1e-6,
                "时序控制账户不符",
            )
        index = int(np.searchsorted(DATE[alt], CONFIGS[alt][a]))
        multipliers = policies[alt][index : index + len(ledger), 4]
        excess = size_breaches(ledger, multipliers, cfg[0], job[5])
        records.append([*job, alt, label, *metrics, *decision.sum(0), *excess])
        if label == "全程":
            examples.append(([*job, alt], ledger))
        if log:
            audits["-".join(map(str, (*job, alt)))] = trace
        if success:
            folder = OUTPUT / "qualified"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    windows = None
    if base_case(job):
        windows = np.empty((len(ROLL), len(COLS) + 4))
        for i, (_, alt, a, b, parts) in enumerate(ROLL):
            flag, fail, ledger, state, _, _ = replay(cfg, active, policies, alt, a, b, parts, False)
            windows[i] = score_short(flag, fail, ledger, state)
        if job[-1] == 0:
            np.testing.assert_array_equal(windows, SHORT[job[:7]])
    return records, examples, audits, windows


def configs():
    return [
        (e, 0.05, b, i, k, f, r, p)
        for e in SPEC["环境"]
        for b in (0, 1)
        for i in SPEC["策略"]
        for k in SPEC["隔夜"]
        for f in SPEC["复投"]
        for r in SPEC["补单"]
        for p in range(len(SPEC["调节"]))
        if (i == 1 and k == 2 and f == 0.25 and r == 0)
        or (p in (0, 1, 2) and (not b or (k == 2 and f == 0.25)))
    ]


def main(workers):
    clock = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/pressure_allocation.py")),
    }
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in saved["files"].items()),
            "结果变化",
        )
        return
    prepare()
    jobs = configs()
    assess(next(v for v in jobs if base_case(v) and not v[-1]))
    ready = time.monotonic()
    print("已复现固定额度基准", len(jobs), ready - clock, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        data = list(pool.map(assess, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = [r for result in data for r in result[0]]
    labels = (
        ["环境", "维护率", "剔除", "候选", "隔夜规则", "复投", "补单", "调节", "名单", "起始月"]
        + HEAD
        + ["后续笔数", "后续金额", "新增首单", "预算收紧", "重试", "检查", "暂缓", "超预算留仓日", "最大超额"]
    )
    require(len(rows) == len(jobs) * len(STARTS) and all(len(v) == len(labels) for v in rows), "汇总字段有误")
    write_csv(OUTPUT / "accounts.csv", labels, rows)
    samples = [v for r in data for v in r[1]]
    trades = {k: v for r in data for k, v in r[2].items()}
    windows = [(job, r[3]) for job, r in zip(jobs, data, strict=True) if r[3] is not None]
    matrix = np.stack([v for _, v in windows])
    require(matrix.shape[1:] == (len(ROLL), len(COLS) + 4), "滚动索引不符")
    np.savez_compressed(
        OUTPUT / "windows.npz",
        grid=matrix,
        jobs=np.array([j for j, _ in windows]),
        starts=np.array([v[:2] for v in ROLL]),
    )
    np.savez_compressed(
        OUTPUT / "samples.npz",
        jobs=np.array([v[0] for v in samples]),
        ledger=np.stack([v[1] for v in samples]),
    )
    np.savez_compressed(OUTPUT / "trades.npz", **trades)
    np.savez_compressed(
        OUTPUT / "state.npz",
        **{f"signals-{a}-{b}-{c}": v for (a, b, c), v in REGIME.items()},
        **{f"scale-{a}-{b}-{c}": v for (a, b, c), v in SCALE.items()},
        clock=DATE[0],
    )
    files = {
        f: digest(OUTPUT / f)
        for f in ("accounts.csv", "windows.npz", "samples.npz", "trades.npz", "state.npz")
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "records": len(rows),
            "passed": int(matrix[:, :, -2].sum()),
            "prep": ready - clock,
            "elapsed": time.monotonic() - clock,
        },
    )
    print("完成", len(rows), matrix.shape, int(matrix[:, :, -2].sum()), time.monotonic() - clock)


if __name__ == "__main__":
    main(int(sys.argv[1]))
