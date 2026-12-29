from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import BLOCKS, CONFIGS, INPUTS, adjust, prepare
from pilot_boundary_liquidity import OUTPUT as PRIOR
from pilot_cash_rolling import COLS, summary
from pilot_continuous_capital import STARTS, account, schedule
from pilot_exit_reserve import ROLL
from pressure_audit import HOME, tab

from sim.capital_floor import minimum_budget, trapped
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.shadow_reserve import impact, paused_days, restrict_hours

OUTPUT = HOME / "reserve-shadow-195"
PLAN = OUTPUT.with_suffix(".json")
KEY = "9c0b3e23a738b41408d12c518ac5c255a1116467d55a16be8bf869550b69056e"
SPEC = read(PLAN)["design"]
POLICIES = {}
DAILY = {}
CONTROL = {}
FLOOR = {}
PRICE = {}
DATES = {}
FIELDS = []
INDEX = {}


def holdings(env, margin, pair, limit, ban):
    return (env, margin, pair, limit, ban, SPEC["复投"], 1)


def initialize():
    prepare()
    table = tab(PRIOR / "accounts.csv")
    FIELDS.extend(table.columns[8:])
    for row in table.itertuples():
        if row.政策 == 5 and row.复投率 == SPEC["复投"] and row.日损模式 == 1:
            CONTROL[row.环境, row.维护率, row.配置, row.退出线, row.剔除, row.名单, row.起始月] = row
    for alt, label, a, b, scope, _ in STARTS:
        if label != "全程":
            continue
        days = CONFIGS[alt][a:b:24]
        DATES[alt] = days
        INDEX[alt] = a
        cash = np.concatenate(
            [
                minimum_budget(BLOCKS[k]["ranges"], BLOCKS[k]["lots"], BLOCKS[k]["clock"], 1.0002)[i:j]
                for k, i, j in scope
            ]
        )
        measure = cash.reshape(-1, 24).min(1)
        FLOOR[alt] = np.minimum.accumulate(measure[::-1])[::-1]
        for ban in (0, 1):
            sim = np.full((len(days), 2), np.nan)
            for e in SPEC["环境"]:
                cfg = adjust(holdings(e, 0.05, SPEC["主配置"], 10.1, ban), 5)
                for j, index in enumerate(range(a, b, 24)):
                    status, _, record, _ = account(
                        cfg, 1, 192, alt, index, index + 24, schedule(alt, index, index + 24)
                    )
                    if not status:
                        sim[j, e] = record[0, 13]
            DAILY[alt, ban] = sim
            for shift in SPEC["平移日"]:
                masks, observed = paused_days(sim, SPEC["窗口"], SPEC["隔离"], shift)
                k = len(days) // 2
                test, subset = paused_days(sim[:k], SPEC["窗口"], SPEC["隔离"], shift)
                np.testing.assert_array_equal(test, masks[:, :k])
                np.testing.assert_array_equal(subset, observed[:k])
                POLICIES[alt, ban, shift] = masks
                PRICE[alt, ban, shift] = observed
    common = DATES[0] < int(BLOCKS[(2026, 0)]["clock"][0]) - 86400
    for ban in (0, 1):
        np.testing.assert_array_equal(DAILY[0, ban][common], DAILY[1, ban][common])


def apply_guard(job):
    env, mm, pair, limit, ban, method, lag = job
    cfg = adjust(holdings(env, mm, pair, limit, ban), 5)
    entry = int(cfg[8])
    for key in BLOCKS:
        data = INPUTS[entry, 192, key]
        days = DATES[key[1]]
        paused = POLICIES[key[1], ban, lag][method]
        mask = restrict_hours(data[0], days, paused, SPEC["时区"], data[7])
        INPUTS[entry, 195, key] = (*data[:7], mask)
    return cfg


def run(job):
    _env, mm, pair, limit, ban, rule, lag = job
    cfg = apply_guard(job)
    reports = []
    ledger_examples = []
    main = pair == SPEC["主配置"] and mm == 0.05 and limit == 10.1 and not lag
    for alt, label, a, b, scope, months in STARTS:
        t = int(CONFIGS[alt][a])
        status, when, record, state = account(cfg, 1, 195, alt, a, b, scope)
        metrics = score_days(t, record, state, SPEC["本金"], status, when, SPEC["目标"], months)
        if not rule and (*job[:5], alt, label) in CONTROL:
            ref = CONTROL[(*job[:5], alt, label)]
            require(
                ref.状态 == status and abs(ref.已结净额 - metrics[5]) < 1e-6 and ref.达标日 == metrics[14],
                "早退基准金额不符",
            )
        first = (a - INDEX[alt]) // 24
        n = metrics[2]
        final = first + n
        selected = POLICIES[alt, ban, lag][rule, first:final]
        require(not record[:n, 5][selected].any(), "停开日出现成交")
        crossing, *_ = trapped(record[:n], FLOOR[alt][first:final], np.zeros(n), cfg[0], cfg[3], cfg[2])
        reports.append([*job, alt, label, *metrics, int(selected.sum()), int(crossing >= 0)])
        if label == "全程" and main:
            ledger_examples.append(([*job, alt], record))
        if metrics[17] or metrics[18]:
            path = OUTPUT / "success"
            path.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(path / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=record)
    short = None
    if main:
        short = np.empty((len(ROLL), len(COLS)))
        for i, (_, alt, a, b, scope) in enumerate(ROLL):
            status, when, record, state = account(cfg, 1, 195, alt, a, b, scope)
            short[i] = summary(record, status, when, state[4])
    return reports, ledger_examples, short


def combinations():
    return [
        (e, m, p, t, b, i, l)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for p in SPEC["配置"]
        for t in SPEC["退出"]
        for b in (0, 1)
        for i in (range(len(SPEC["规则"])) if m == 0.05 and t == 10.1 else [0, 1])
        for l in (SPEC["平移日"] if i == 1 and m == 0.05 and t == 10.1 and not b else [0])
    ]


def record_effects():
    result = []
    raw = {}
    for (alt, ban, shift), mask in POLICIES.items():
        key = f"{alt}-{ban}-{shift}"
        raw[key + "-pause"] = mask
        raw[key + "-known"] = PRICE[alt, ban, shift]
        if not shift:
            raw[f"{alt}-{ban}-reference"] = DAILY[alt, ban]
            raw[f"{alt}-dates"] = DATES[alt]
        for i, decisions in enumerate(mask):
            for e in SPEC["环境"]:
                result.append([alt, ban, shift, i, e, *impact(DAILY[alt, ban][:, e], decisions)])
    write_csv(
        OUTPUT / "impact.csv",
        [
            "名单",
            "剔除",
            "平移",
            "规则",
            "环境",
            "停开日",
            "未核对",
            "错过次数",
            "避免次数",
            "错过金额",
            "避免亏损",
            "净额",
        ],
        result,
    )
    np.savez_compressed(OUTPUT / "reference.npz", **raw)


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    proof = OUTPUT / "proof.json"
    cert = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/shadow_reserve.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    initialize()
    jobs = combinations()
    run(jobs[0])
    ready = time.monotonic()
    print("参考账户与起点", len(jobs), ready - t, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    record_effects()
    rows = [r for group, _, _ in results for r in group]
    header = ["环境", "维护率", "配置", "退出线", "剔除", "规则", "平移"] + FIELDS + ["停开日", "低于交易额"]
    require(
        len(rows) == len(jobs) * len(STARTS) and all(len(v) == len(header) for v in rows),
        "字段或样本数量不同",
    )
    write_csv(OUTPUT / "accounts.csv", header, rows)
    examples = [r for _, s, _ in results for r in s]
    brief = [(job, s[2]) for job, s in zip(jobs, results, strict=True) if s[2] is not None]
    grid = np.stack([v[1] for v in brief])
    require(grid.shape[1:] == (len(ROLL), len(COLS)), "起点明细不一致")
    np.savez_compressed(
        OUTPUT / "examples.npz",
        jobs=np.array([r[0] for r in examples]),
        ledger=np.stack([r[1] for r in examples]),
    )
    np.savez_compressed(
        OUTPUT / "windows.npz",
        jobs=np.array([r[0] for r in brief]),
        grid=grid,
        starts=np.array([r[:2] for r in ROLL]),
    )
    files = {
        f: digest(OUTPUT / f)
        for f in ("accounts.csv", "examples.npz", "windows.npz", "impact.csv", "reference.npz")
    }
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "success").glob("*.npz")})
    frozen(
        proof,
        {
            **cert,
            "files": files,
            "n": len(rows),
            "passed": int(grid[:, :, -1].sum()),
            "prep": ready - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("长期账户", len(rows), "短期", grid.shape, "达标", int(grid[:, :, -1].sum()), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
