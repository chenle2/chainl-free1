from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_cash_rolling import summary
from pilot_exit_reserve import BLOCKS, CACHE, CALENDAR, CONFIGS, INPUTS, config, prepare
from pilot_settled_fraction import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.calendar_windows import pieces
from sim.continuous_cash import run_section, score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "continuous-capital-191"
PLAN = OUTPUT.with_suffix(".json")
KEY = "28b4c8bc2238b32b0f5f35d3e90893fd6622274a6e5997db1c3b636716b9ae8f"
SPEC = read(PLAN)["design"]
STARTS = []
COMPARED = {}
REFERENCES = {}
INDEX = {}
MONTHS = {}


def schedule(alt, a, b):
    keys = (*YEARS[1:4], (2026, alt))
    lengths = [len(BLOCKS[k]["clock"]) for k in keys]
    return [(keys[i], left, right) for i, left, right in pieces(lengths, a, b)]


def context():
    prepare(read(PLAN)["inputs"][str(CACHE / "proof.json")])
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as v:
        values = v["grid"]
        for i, key in enumerate(v["jobs"]):
            REFERENCES[tuple(key)] = values[i]
        INDEX.update({tuple(slot): j for j, slot in enumerate(v["starts"])})
    prior = tab(PRIOR / "months.csv")
    with np.load(PRIOR / "daily.npz", allow_pickle=False) as z:
        ledger = z["ledger"]
        for i, r in enumerate(prior.itertuples()):
            key = (r.环境, r.维护率, r.配置, r.清仓阈值, r.剔除, r.复投率, r.名单, r.月份)
            MONTHS[key] = (int(r.状态), ledger[i, : int(r.天数)].copy())
    for alt in (0, 1):
        stamps = CONFIGS[alt]
        pivots = np.flatnonzero((stamps + SPEC["时区"]) % 86400 == 0)
        pivots = pivots[pivots + 24 <= len(stamps)]
        end = int(pivots[-1] + 24)
        first = int(pivots[0])
        require((end - first) // 24 == 1453, "连续起点数量有误")
        firsts = [("全程", first), *((label, a) for label, a, _ in CALENDAR[alt])]
        for label, a in firsts:
            ranges = [((c - a) // 24, (d - a) // 24) for _, c, d in CALENDAR[alt] if c >= a]
            STARTS.append((alt, label, a, end, schedule(alt, a, end), ranges))
            COMPARED[alt, a] = schedule(alt, a, a + 720)
    require(len(STARTS) == 94, "自然月起点缺失")


def settings(job):
    e, mm, pair, t, _, fraction, _ = job
    cfg = config(e, mm, pair, t)[0]
    cfg[3] = fraction
    require(abs(cfg[7] - SPEC["控制比例"]) < 1e-8 and cfg[0] == SPEC["初始"], "资金或日损预算不同")
    return cfg


def account(cfg, mode, arm, alt, a, b, parts):
    first = (CONFIGS[alt][a] + SPEC["时区"]) // 86400
    capital = SPEC["初始"]
    state = np.array([capital, capital, 0.0, capital, 0.0])
    records = np.zeros(((b - a) // 24, 17))
    records[:, 11] = np.inf
    for key, left, right in parts:
        source = INPUTS[int(cfg[8]), arm, key]
        status, h, m = run_section(*source, cfg, left, right, state, first, records, mode, SPEC["每日上限"])
        if status:
            return status, int(source[0][h] + m * 60), records, state
    return 0, -1, records, state


def batch(job):
    cfg = settings(job)
    arm = 10 if job[4] else 0
    mode = job[-1]
    fixed = job[:-1]
    ref = fixed in REFERENCES and (mode == 0 or (mode == 1 and job[5] == 1.0))
    rows = []
    detailed = []
    n = 0
    m = 0
    for alt, label, a, b, parts, months in STARTS:
        t = int(CONFIGS[alt][a])
        status, fail, ledger, state = account(cfg, mode, arm, alt, a, b, parts)
        if ref:
            if (t, alt) in INDEX:
                short, at, example, check = account(cfg, mode, arm, alt, a, a + 720, COMPARED[alt, a])
                expected = REFERENCES[fixed][INDEX[t, alt]]
                np.testing.assert_allclose(
                    summary(example, short, at, check[4]), expected, rtol=0, atol=1e-6, equal_nan=True
                )
                np.testing.assert_allclose(ledger[:30], example, rtol=0, atol=1e-6)
                n += 1
            key = (*fixed, alt, label)
            if key in MONTHS:
                code, original = MONTHS[key]
                np.testing.assert_allclose(ledger[: len(original)], original, rtol=0, atol=1e-6)
                if code:
                    require(code == status, "控制窗口失败原因变化")
                m += 1
        metrics = score_days(t, ledger, state, SPEC["初始"], status, fail, SPEC["日额"], months)
        rows.append([*job, alt, label, *metrics])
        if label == "全程" and job[2] == SPEC["主配置"] and job[1] == 0.05:
            detailed.append(([*job, alt], ledger))
        if metrics[17] or metrics[18]:
            saved = OUTPUT / "reached"
            saved.mkdir(parents=True, exist_ok=True)
            key = "-".join(map(str, (*job, alt, label)))
            np.savez_compressed(saved / (key + ".npz"), ledger=ledger, state=state)
    return rows, detailed, n, m


def jobs():
    return [
        (e, m, pair, t, ban, fraction, mode)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for pair in SPEC["配置"]
        for t in SPEC["退出"]
        for ban in (0, 1)
        if not ban or (m == 0.05 and pair == SPEC["主配置"])
        for fraction in SPEC["复投"]
        for mode in SPEC["日损"]
    ]


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "归档变化"
    )
    digest_path = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/continuous_cash.py"))}
    if digest_path.exists():
        existing = read(digest_path)
        require(
            all(existing[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in existing["files"].items()),
            "证据变化",
        )
        print("已复核")
        return
    context()
    cases = jobs()
    batch(cases[0])
    ready = time.monotonic()
    print("核对起点", len(STARTS), len(cases), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(batch, cases))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    columns = [
        "环境",
        "维护率",
        "配置",
        "退出线",
        "剔除",
        "复投率",
        "日损模式",
        "名单",
        "起始月",
        "起点",
        "天数",
        "结清天数",
        "状态",
        "失败时点",
        "已结净额",
        "已结余额",
        "整段净额",
        "每小时",
        "回撤",
        "最差日",
        "最好日",
        "最低余额",
        "最高余额",
        "达标日",
        "最长连续",
        "连续起点",
        "通过30",
        "通过月",
        "完整月",
        "盈利日",
        "空仓日",
        "最长空仓",
        "空仓起点",
        "日损触发",
        "开仓",
        "手续费",
        "资金费",
        "数量拦截日",
        "保证金拦截日",
        "最高敞口",
        "最深日损",
    ]
    rows = [r for v in results for r in v[0]]
    require(
        len(rows) == len(STARTS) * len(cases) and all(len(r) == len(columns) for r in rows),
        "账户数目或字段错误",
    )
    write_csv(OUTPUT / "accounts.csv", columns, rows)
    details = [r for v in results for r in v[1]]
    np.savez_compressed(
        OUTPUT / "examples.npz",
        jobs=np.array([r[0] for r in details]),
        ledger=np.stack([r[1] for r in details]),
    )
    files = {f: digest(OUTPUT / f) for f in ("accounts.csv", "examples.npz")}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "reached").glob("*.npz")})
    frozen(
        digest_path,
        {
            **meta,
            "files": files,
            "control30": sum(r[2] for r in results),
            "controlMonths": sum(r[3] for r in results),
            "n": len(rows),
            "prepare": ready - start,
            "elapsed": time.monotonic() - start,
        },
    )
    print("完成", len(rows), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
