from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_cash_router import (
    CASH,
    CONFIGS,
    DATE,
    FLOOR,
    LABELS,
    NAMES,
    ROLL,
    STARTS,
    VALID,
    account,
    load_variables,
    routes,
    save,
)
from pilot_cash_router import OUTPUT as REFERENCE
from pilot_reserve_warmup import OUTPUT as MARKS
from pressure_audit import HOME, tab

from sim.capital_floor import trapped
from sim.continuous_cash import score_days
from sim.decision_evidence import resample_blocks, simultaneous_bounds, without_periods
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.individual_routing import fixed_actions, flags, individual_routing, variants
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "family-capital-201"
PLAN = OUTPUT.with_suffix(".json")
KEY = "9304c7a6ce01235ac1aadfd0bc20f3dc12edf0a603693c728538ea6449b5a1ee"
SPEC = read(PLAN)["design"]
MATRIX = {}
OPTIONS = []
KNOWN = {}
MATCHED = {}


def initialize():
    load_variables()
    OPTIONS.extend(variants(NAMES, SPEC["对照"]))
    require(len(OPTIONS) == 108, "方法数错误")
    with np.load(MARKS / "before.npz", allow_pickle=False) as earlier:
        for key, (dates, net, valid, _, base) in LABELS.items():
            alt, ban = key
            require(len(dates) - SPEC["准备天数"] == len(DATE[alt]), "启动期错误")
            masks = flags(net[:, 1], valid[:, 1], SPEC)
            for k in [121, 721, len(dates) - 1]:
                observed = flags(net[:, 1, :k], valid[:, 1, :k], SPEC)
                np.testing.assert_array_equal(observed, masks[:, : k - SPEC["准备天数"]])
            np.testing.assert_array_equal(earlier[f"{alt}-{ban}-1"][6], masks[base])
            MATRIX[key] = individual_routing(masks, base, OPTIONS)
            require((VALID[key] == 0).all(), "固定金额时段有缺口")
    with np.load(REFERENCE / "windows.npz", allow_pickle=False) as prior:
        records = prior["grid"]
        np.testing.assert_array_equal(prior["starts"], np.array([k[:2] for k in ROLL]))
        for i, job in enumerate(prior["jobs"]):
            if job[-1] in (0, 1):
                MATCHED[tuple(job)] = records[i]
    for r in tab(REFERENCE / "accounts.csv").itertuples():
        if r.方案 in (0, 1):
            KNOWN[r.环境, r.维护率, r.剔除, r.日损模式, r.方案, r.名单, r.起始月] = r


def run(job):
    _, _, ban, rule, mode = job
    cfg = routes(*job, MATRIX)
    rows = []
    full = []
    for alt, label, a, b, parts, months in STARTS:
        t = int(CONFIGS[alt][a])
        status, failure, ledger, state = account(cfg, rule, 200, alt, a, b, parts)
        value = score_days(t, ledger, state, SPEC["本金"], status, failure, SPEC["日目标"], months)
        if mode <= 1:
            ref = KNOWN[(*job, alt, label)]
            require(
                ref.状态 == status
                and ref.结清天数 == value[2]
                and ref.最长连续 == value[15]
                and abs(ref.已结净额 - value[5]) < 1e-6,
                "原始金额核对失败",
            )
        i = int(np.searchsorted(DATE[alt], t))
        n = value[2]
        selected = MATRIX[alt, ban][mode, i : i + n]
        paused = selected < 0
        alternative = (~paused) & (selected != OPTIONS[0][0])
        require(not ledger[:n, 5][paused].any(), "暂停日错误成交")
        fail = trapped(ledger[:n], FLOOR[alt][i : i + n], np.zeros(n), cfg[0], cfg[3], cfg[2])[0]
        rows.append(
            [
                *job,
                alt,
                label,
                *value,
                int(paused.sum()),
                int(alternative.sum()),
                int((alternative & (ledger[:n, 5] > 0)).sum()),
                int(fail >= 0),
            ]
        )
        if label == "全程":
            full.append(([*job, alt], ledger))
        if value[17] or value[18]:
            folder = OUTPUT / "success"
            folder.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    short = np.empty((len(ROLL), len(COLS)))
    for i, (_, alt, a, b, parts) in enumerate(ROLL):
        flag, failed, ledger, state = account(cfg, rule, 200, alt, a, b, parts)
        short[i] = summary(ledger, flag, failed, state[4])
    if mode <= 1:
        np.testing.assert_array_equal(short, MATCHED[job])
    return rows, full, short


def inference():
    metadata = []
    values = []
    scores = []
    for (alt, ban), track in MATRIX.items():
        for e in SPEC["环境"]:
            observed = fixed_actions(CASH[alt, ban][:, e], track)
            delta = observed - observed[:, 1:2]
            values.append(delta)
            for mode, (i, rule) in enumerate(OPTIONS):
                series = observed[:, mode]
                metadata.append((mode, *NAMES[i], rule, e, alt, ban))
                scores.append(
                    [
                        series.sum(),
                        int((series >= 10).sum()),
                        int((series < 0).sum()),
                        delta[:, mode].sum(),
                        int((abs(delta[:, mode]) > 1e-8).sum()),
                    ]
                )
    direct = np.column_stack(values) / 24
    rng = np.random.default_rng(SPEC["种子"])
    estimates = resample_blocks(direct, SPEC["块长"], SPEC["样本"], rng)
    rate, error, individual, joint, cut = simultaneous_bounds(direct, estimates, SPEC["水平"])
    periods = without_periods(DATE[0], direct * 24, SPEC["时区"])
    rows = []
    for n, labels in enumerate(metadata):
        finite = np.isfinite(joint[n])
        rows.append(
            [
                *labels,
                *scores[n],
                rate[n],
                error[n],
                individual[n] if finite else None,
                joint[n] if finite else None,
                periods[0][3][n],
                periods[1][3][n],
            ]
        )
    write_csv(
        OUTPUT / "comparison.csv",
        [
            "方案",
            "基础",
            "编号",
            "规则",
            "环境",
            "名单",
            "剔除",
            "净额",
            "达标日",
            "亏损日",
            "直接变化",
            "净额变动日",
            "每小时变化",
            "标准误",
            "单项下界",
            "联合下界",
            "移除正月",
            "移除正年",
        ],
        rows,
    )
    write_csv(
        OUTPUT / "policies.csv",
        ["方案", "基础", "编号", "规则"],
        [[k, *NAMES[i], rule] for k, (i, rule) in enumerate(OPTIONS)],
    )
    np.savez_compressed(
        OUTPUT / "policies.npz", **{f"{a}-{b}": x for (a, b), x in MATRIX.items()}, stamp=DATE[0]
    )
    return len(metadata), float(cut), int((joint > 0).sum())


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "原始证据变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/individual_routing.py")),
    }
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    initialize()
    jobs = [
        (e, SPEC["维持率"], b, 1, mode) for e in SPEC["环境"] for b in (0, 1) for mode in range(len(OPTIONS))
    ]
    run(jobs[0])
    run(jobs[1])
    ready = time.monotonic()
    print("已核实控制", len(jobs), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    n, passes = save(OUTPUT, jobs, results)
    contrasts, threshold, support = inference()
    files = {
        f: digest(OUTPUT / f)
        for f in (
            "accounts.csv",
            "windows.npz",
            "examples.npz",
            "policies.npz",
            "comparison.csv",
            "policies.csv",
        )
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "success").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "profiles": n,
            "passed": passes,
            "comparisons": contrasts,
            "cutoff": threshold,
            "support": support,
            "prep": ready - start,
            "total": time.monotonic() - start,
        },
    )
    print("比较", n, passes, support, time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
