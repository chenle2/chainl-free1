from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_continuous_capital import STARTS, account, context, settings
from pilot_exit_reserve import BLOCKS, CONFIGS, INPUTS, ROLL
from pilot_reserve_warmup import OUTPUT as PRIOR
from pilot_rotation_library import OUTPUT as LIBRARY
from pressure_audit import HOME, tab

from sim.capital_floor import minimum_budget, trapped
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.reference_selection import fixed_contribution, routed_signals, selection_matrix
from sim.regime_observation import digest

OUTPUT = HOME / "cash-router-200"
PLAN = OUTPUT.with_suffix(".json")
KEY = "199b4c6f02915b6e81c3519ddf87afe29fcf6ab83ef84a69315c0cef8763407a"
SPEC = read(PLAN)["design"]
DATE = {}
NAMES = []
CODES = {}
TARGET = {}
ROLLING = {}
FLOOR = {}
PRIORITY = {}
FIELDS = []
ACTIVE = {}
VALID = {}
BENCH = {}
LABELS = {}
CASH = {}


def load_variables():
    context()
    with (
        np.load(LIBRARY / "targets.npz", allow_pickle=False) as mat,
        np.load(LIBRARY / "days.npz", allow_pickle=False) as values,
    ):
        series = mat["series"]
        days = values["ledger"]
        status = values["status"]
        choices = mat["choices"]
        valid = status == 0
        n = SPEC["先前记录"]
        NAMES.extend(tuple(k) for k in mat["jobs"])
        require(len(set(NAMES)) == len(NAMES), "候选名称重复")
        base = NAMES.index(tuple(SPEC["原策略"]))
        require(series[n] == int(CONFIGS[0][STARTS[0][2]]) and len(series[n:]) == 1453, "起点有误")
        for alt, label, a, b, scope, _ in STARTS:
            if label != "全程":
                continue
            np.testing.assert_array_equal(CONFIGS[alt][a:b:24], series[n:])
            reference = np.concatenate(
                [
                    minimum_budget(BLOCKS[k]["ranges"], BLOCKS[k]["lots"], BLOCKS[k]["clock"], 1.0002)[i:j]
                    for k, i, j in scope
                ]
            )
            FLOOR[alt] = np.minimum.accumulate(reference.reshape(-1, 24).min(1)[::-1])[::-1]
            DATE[alt] = series[n:]
            for ban in (0, 1):
                TARGET[alt, ban] = choices[:, :, ban, alt, n:]
                ACTIVE[alt, ban] = days[:, :, ban, alt, n:, 5]
                CASH[alt, ban] = days[:, :, ban, alt, n:, 13]
                VALID[alt, ban] = status[:, :, ban, alt, n:]
                LABELS[alt, ban] = (
                    series,
                    days[:, :, ban, alt, :, 13],
                    valid[:, :, ban, alt],
                    days[:, :, ban, alt, :, 5] > 0,
                    base,
                )
    prior = tab(PRIOR / "accounts.csv")
    FIELDS.extend(prior.columns[11:-2])
    for row in prior.itertuples():
        if (
            row.配置 == 0
            and row.退出线 == 10.1
            and row.复投率 == 0.5
            and (row.规则, row.预热) in [(0, 0), (6, 1)]
        ):
            BENCH[row.环境, row.维护率, row.剔除, row.日损模式, int(row.规则 == 6), row.名单, row.起始月] = (
                row
            )
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as source:
        data = source["grid"]
        np.testing.assert_array_equal(source["starts"], np.array([r[:2] for r in ROLL]))
        for i, (e, m, p, t, ban, f, rule, mode, warm) in enumerate(source["jobs"]):
            if p == 0 and t == 10.1 and f == 0.5 and (mode, warm) in [(0, 0), (6, 1)]:
                ROLLING[e, m, ban, rule, int(mode == 6)] = data[i]


def prepare():
    load_variables()
    with np.load(PRIOR / "before.npz", allow_pickle=False) as source:
        for alt in (0, 1):
            for ban in (0, 1):
                key = alt, ban
                dates, profit, valid, traded, base = LABELS[key]
                results = selection_matrix(dates, profit, valid, traded, base, SPEC)
                times = dates[SPEC["先前记录"] :]
                np.testing.assert_array_equal(times, DATE[alt])
                np.testing.assert_array_equal(results[1], source[f"{alt}-{ban}-1"][6])
                for n in [121, 257, 812, len(dates) - 1]:
                    part = selection_matrix(
                        dates[:n], profit[:, :, :n], valid[:, :, :n], traded[:, :, :n], base, SPEC
                    )
                    for actual, prefix in zip(results, part, strict=True):
                        np.testing.assert_array_equal(actual[..., : n - SPEC["先前记录"]], prefix)
                CODES[key] = results[0]
                PRIORITY[key] = results[1:]
        end = DATE[0] < int(BLOCKS[2026, 1]["clock"][0]) - 86400
        for ban in (0, 1):
            np.testing.assert_array_equal(CODES[0, ban][:, end], CODES[1, ban][:, end])


def routes(env, mm, ban, rule, policy, codes):
    cfg = settings((env, mm, 0, 10.1, ban, 0.5, rule))
    slot = int(cfg[8])
    for key, info in BLOCKS.items():
        alt = key[1]
        source = INPUTS[slot, 0, key]
        orders = routed_signals(
            info["clock"], DATE[alt], codes[alt, ban][policy], TARGET[alt, ban][:, env], SPEC["时间偏移"]
        )
        INPUTS[slot, 200, key] = (*source[:6], orders, source[7])
    return cfg


def evaluate(job, codes):
    _e, m, ban, rule, policy = job
    cfg = routes(*job, codes)
    rows = []
    details = []
    for alt, label, a, b, scope, months in STARTS:
        t = int(CONFIGS[alt][a])
        flag, failed, ledger, state = account(cfg, rule, 200, alt, a, b, scope)
        result = score_days(t, ledger, state, 80.0, flag, failed, 10.0, months)
        if policy <= 1 and (*job, alt, label) in BENCH:
            ref = BENCH[(*job, alt, label)]
            require(
                ref.状态 == flag
                and abs(ref.已结净额 - result[5]) < 1e-6
                and ref.达标日 == result[14]
                and ref.最长连续 == result[15],
                "参考账户结果变化",
            )
        n = result[2]
        first = int(np.searchsorted(DATE[alt], t))
        end = first + n
        select = codes[alt, ban][policy, first:end]
        pause = select < 0
        alternate = (~pause) & (select != LABELS[alt, ban][-1])
        require(not ledger[:n, 5][pause].any(), "暂停期交易")
        amount = trapped(ledger[:n], FLOOR[alt][first:end], np.zeros(n), cfg[0], cfg[3], cfg[2])[0]
        rows.append(
            [
                *job,
                alt,
                label,
                *result,
                int(pause.sum()),
                int(alternate.sum()),
                int((alternate & (ledger[:n, 5] > 0)).sum()),
                int(amount >= 0),
            ]
        )
        if label == "全程" and m == 0.05:
            details.append(([*job, alt], ledger))
        if result[17] or result[18]:
            folder = OUTPUT / "qualified"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    brief = None
    if m == 0.05:
        brief = np.empty((len(ROLL), len(COLS)))
        for i, (_, alt, a, b, scope) in enumerate(ROLL):
            flag, failure, ledger, state = account(cfg, rule, 200, alt, a, b, scope)
            brief[i] = summary(ledger, flag, failure, state[4])
        if policy <= 1:
            np.testing.assert_array_equal(brief, ROLLING[job])
    return rows, details, brief


def run(job):
    return evaluate(job, CODES)


def fixed_outcomes():
    rows = []
    decisions = {"jobs": np.array(NAMES), "series": DATE[0]}
    for (alt, ban), methods in CODES.items():
        masks, near, far, valid = PRIORITY[alt, ban]
        prefix = f"{alt}-{ban}"
        decisions[prefix + "-choices"] = methods
        decisions[prefix + "-eligible"] = valid
        decisions[prefix + "-near"] = near
        decisions[prefix + "-far"] = far
        for e in SPEC["环境"]:
            profit = CASH[alt, ban][:, e]
            state = VALID[alt, ban][:, e]
            slot = TARGET[alt, ban][:, e]
            for mode, labels in enumerate(methods):
                changes = fixed_contribution(profit, state, labels, methods[1])
                idx = np.flatnonzero((labels >= 0) & masks)
                candidate = labels[idx]
                altered = np.any(slot[candidate, idx] != 0, axis=(1, 2))
                filled = ACTIVE[alt, ban][candidate, e, idx] > 0
                require(not (filled & ~altered).any(), "无目标却有成交")
                rows.append(
                    [
                        alt,
                        ban,
                        e,
                        mode,
                        len(idx),
                        int(altered.sum()),
                        int(filled.sum()),
                        int(np.isnan(changes).sum()),
                        int((changes > 1e-7).sum()),
                        int((changes < -1e-7).sum()),
                        float(np.nansum(changes)),
                        float(np.nansum(changes[idx])),
                    ]
                )
    write_csv(
        OUTPUT / "effects.csv",
        [
            "名单",
            "剔除",
            "环境",
            "方案",
            "替代日",
            "有目标",
            "成交日",
            "缺失",
            "正影响",
            "负影响",
            "直接变化",
            "暂停期变化",
        ],
        rows,
    )
    np.savez_compressed(OUTPUT / "evidence.npz", **decisions)


def save(folder, jobs, outputs):
    report = [r for group, _, _ in outputs for r in group]
    head = (
        ["环境", "维护率", "剔除", "日损模式", "方案", "名单", "起始月"]
        + FIELDS
        + ["停开日", "替代日", "替代成交日", "低于交易额"]
    )
    require(
        len(report) == len(jobs) * len(STARTS) and all(len(r) == len(head) for r in report), "结果数量不符"
    )
    folder.mkdir(exist_ok=True, parents=True)
    write_csv(folder / "accounts.csv", head, report)
    details = [r for _, rows, _ in outputs for r in rows]
    short = [(job, v[2]) for job, v in zip(jobs, outputs, strict=True) if v[2] is not None]
    grid = np.stack([v for _, v in short])
    require(grid.shape[1:] == (len(ROLL), len(COLS)), "滚动结果不完整")
    np.savez_compressed(
        folder / "windows.npz",
        grid=grid,
        jobs=np.array([v for v, _ in short]),
        starts=np.array([s[:2] for s in ROLL]),
    )
    np.savez_compressed(
        folder / "examples.npz",
        jobs=np.array([v for v, _ in details]),
        ledger=np.stack([v for _, v in details]),
    )
    return len(report), int(grid[:, :, -1].sum())


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "冻结输入有变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/reference_selection.py")),
    }
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    prepare()
    jobs = [
        (e, m, b, r, mode)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for b in (0, 1)
        for r in SPEC["日损"]
        for mode in range(len(SPEC["规则"]))
    ]
    run(jobs[0])
    run(jobs[1])
    prepared = time.monotonic()
    print("原始及暂停路径对齐", len(jobs), prepared - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        data = list(pool.map(run, jobs))
    count, passes = save(OUTPUT, jobs, data)
    fixed_outcomes()
    files = {
        f: digest(OUTPUT / f)
        for f in ("accounts.csv", "windows.npz", "examples.npz", "effects.csv", "evidence.npz")
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "qualified").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "accounts": count,
            "passed": passes,
            "prep": prepared - t,
            "total": time.monotonic() - t,
        },
    )
    print("逐日切换", count, passes, time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
