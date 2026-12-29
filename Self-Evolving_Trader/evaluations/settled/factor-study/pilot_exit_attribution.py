from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_cash_rolling import summary
from pilot_exit_reserve import (
    BLOCKS,
    CACHE,
    CAL,
    CONFIGS,
    INPUTS,
    ROLL,
    config,
    prepare,
)
from pilot_exit_reserve import OUTPUT as PRIOR
from pilot_leveraged_calendar import one
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.exit_attribution import split_change
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "exit-attribution-181"
PLAN = OUTPUT.with_suffix(".json")
KEY = "8940d7a78f07c3f2bcb8365293b57b8e2ad4cde1e8f1a1cf983fdcc3e14f5dc2"
SPEC = read(PLAN)["design"]
MM = SPEC["维护率"]
MAIN = SPEC["原触发"]
NEW = SPEC["新触发"]


def replay(alt, start, cash, cfg, arm):
    keys = (*YEARS[1:4], (2026, alt))
    lengths = [len(BLOCKS[k]["clock"]) for k in keys]
    day = (CONFIGS[alt][start] + SPEC["时区"]) // 86400
    state = np.array([cash, cash, 0.0, cash, 0.0])
    ledger = np.zeros((1, 17))
    ledger[0, 11] = np.inf
    for i, a, b in pieces(lengths, start, start + 24):
        base = INPUTS[int(cfg[8]), arm, keys[i]]
        code, _, _ = simulate(*base, cfg, a, b, state, day, ledger)
        if code:
            return code, None
    require(abs(ledger[0, 1] - state[0]) < 1e-6, "当日结算不符")
    return 0, ledger[0]


def monthly():
    found = tab(PRIOR / "months.csv")
    ref = {
        (r.环境, r.配置, r.清仓阈值, r.名单, r.月份): r
        for r in found.itertuples()
        if r.维护率 == MM and not r.剔除
    }
    contributions = []
    gaps = []
    for env in SPEC["环境"]:
        for pair in SPEC["配置"]:
            configs = [config(env, MM, pair, limit)[0] for limit in (MAIN, NEW)]
            for alt, label, a, b, scope in CAL:
                results = [one((a, b), alt, 0, cfg, scope) for cfg in configs]
                for limit, (code, _, ledger, _) in zip((MAIN, NEW), results, strict=True):
                    r = ref[env, pair, limit, alt, label]
                    require(
                        r.状态 == code
                        and (
                            code
                            or (
                                abs(ledger[:, 13].sum() - r.结算收益) < 1e-6
                                and (ledger[:, 13] >= SPEC["日目标"]).sum() == r.达标天数
                            )
                        ),
                        "逐月控制有误",
                    )
                if any(r[0] for r in results):
                    gaps.append(
                        [
                            env,
                            pair,
                            alt,
                            label,
                            int(CONFIGS[alt][a]),
                            results[0][0],
                            results[1][0],
                            "原始时段",
                        ]
                    )
                    continue
                for i, (base, changed) in enumerate(zip(results[0][2], results[1][2], strict=True)):
                    t = a + i * 24
                    key = [env, pair, alt, label, int(CONFIGS[alt][t])]
                    for row, cfg in zip((base, changed), configs, strict=True):
                        flag, verified = replay(alt, t, row[0], cfg, 0)
                        require(not flag, "逐日状态不符")
                        np.testing.assert_allclose(row, verified, rtol=0, atol=1e-7)
                    first, x = replay(alt, t, base[0], configs[1], 0)
                    second, y = replay(alt, t, changed[0], configs[0], 0)
                    if first or second:
                        gaps.append([*key, first, second, "现金互换"])
                        continue
                    contributions.append([*key, *split_change(base, changed, x, y)])
    return contributions, gaps


def examples():
    start = (date.fromisoformat(SPEC["起始日"]) - date(1970, 1, 1)).days * 86400 - SPEC["时区"]
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as old:
        jobs = {tuple(row): i for i, row in enumerate(old["jobs"])}
        ref = old["grid"]
    records = []
    for ix, (t, alt, a, b, scope) in enumerate(ROLL):
        if t != start:
            continue
        for env in SPEC["环境"]:
            for pair in SPEC["配置"]:
                for limit in SPEC["样例触发"]:
                    cfg = config(env, MM, pair, limit)[0]
                    status, f, raw, state = one((a, b), alt, 0, cfg, scope)
                    known = ref[jobs[env, MM, pair, limit, 0], ix]
                    np.testing.assert_array_equal(summary(raw, status, f, state[4]), known)
                    removed, fail, other, second = one((a, b), alt, 10, cfg, scope)
                    if (env, MM, pair, limit, 1) in jobs:
                        np.testing.assert_array_equal(
                            summary(other, removed, fail, second[4]), ref[jobs[env, MM, pair, limit, 1], ix]
                        )
                    for i, r in enumerate(raw):
                        if r[1] <= 0:
                            break
                        flag, conditional = replay(alt, a + 24 * i, r[0], cfg, 10)
                        entry = other[i]
                        records.append(
                            [
                                alt,
                                env,
                                pair,
                                limit,
                                t + i * 86400,
                                r[0],
                                r[13],
                                r[3],
                                r[4],
                                r[9],
                                r[11] if np.isfinite(r[11]) else None,
                                removed,
                                entry[0] if entry[1] > 0 else None,
                                entry[13] if entry[1] > 0 else None,
                                flag,
                                conditional[13] if not flag else None,
                            ]
                        )
    return records


def main():
    start = time.monotonic()
    sources = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in sources.items()), "输入变化")
    cert = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/exit_attribution.py"))}
    path = OUTPUT / "proof.json"
    if path.exists():
        ref = read(path)
        require(
            all(ref[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / f) == h for f, h in ref["files"].items()),
            "归档有误",
        )
        return
    prepare(sources[str(CACHE / "proof.json")])
    rows, gaps = monthly()
    cases = examples()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    files = {}
    for f, columns, data in [
        (
            "effects.csv",
            "环境 配置 名单 月份 日期 原期初 新期初 原净额 新净额 只改阈值 只改现金 差值 直接 传导 当日变动 原收益率 新收益率",
            rows,
        ),
        ("missing.csv", "环境 配置 名单 月份 日期 原状态 新状态 原因", gaps),
        (
            "case.csv",
            "名单 环境 配置 阈值 日期 期初 原净额 手续费 资金费 最深日损 保证金余量 整段状态 剔除期初 整段剔除 单日状态 同额剔除",
            cases,
        ),
    ]:
        require(all(len(r) == len(columns.split()) for r in data), "字段数量不符")
        write_csv(OUTPUT / f, columns.split(), data)
        files[f] = digest(OUTPUT / f)
    frozen(path, {**cert, "files": files, "seconds": time.monotonic() - start})
    print("拆分", len(rows), "缺口", len(gaps), "留一", len(cases))


if __name__ == "__main__":
    require(len(sys.argv) == 2, "调用参数错误")
    main()
