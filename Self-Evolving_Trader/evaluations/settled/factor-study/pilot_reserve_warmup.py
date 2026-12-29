from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import adjust, prepare
from pilot_cash_rolling import COLS, summary
from pilot_continuous_capital import STARTS, account
from pilot_exit_reserve import BLOCKS, CONFIGS, INPUTS, ROLL
from pilot_prehistory import OUTPUT as WARM
from pilot_shadow_reserve import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.capital_floor import minimum_budget, trapped
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.shadow_reserve import paused_days, restrict_hours

OUTPUT = HOME / "reserve-warmup-197"
PLAN = OUTPUT.with_suffix(".json")
KEY = "7de3479874569f7c162d2202f0eaa220ec265cc48f6987021afac17a504c84c8"
SPEC = read(PLAN)["design"]
DATES = {}
PAUSED = {}
SCORES = {}
FLOORS = {}
ORIGINAL = {}
SHORT = {}
HEAD = []


def initialize():
    prepare()
    previous = tab(PRIOR / "accounts.csv")
    HEAD.extend(previous.columns[7:-2])
    for r in previous.itertuples():
        if r.平移 == 0:
            ORIGINAL[r.环境, r.维护率, r.配置, r.退出线, r.剔除, r.规则, r.名单, r.起始月] = r
    with np.load(PRIOR / "windows.npz", allow_pickle=False) as saved:
        grid = saved["grid"]
        np.testing.assert_array_equal(saved["starts"], np.array([s[:2] for s in ROLL]))
        for i, job in enumerate(saved["jobs"]):
            if not job[-1]:
                SHORT[tuple(job[:-1])] = grid[i]
    with (
        np.load(PRIOR / "reference.npz", allow_pickle=False) as standard,
        np.load(WARM / "warmup.npz", allow_pickle=False) as earlier,
    ):
        days = earlier["time"]
        for alt, label, a, b, scope, _ in STARTS:
            if label != "全程":
                continue
            DATES[alt] = standard[f"{alt}-dates"]
            np.testing.assert_array_equal(DATES[alt], CONFIGS[alt][a:b:24])
            require(np.all(np.diff(np.r_[days, DATES[alt]]) == 86400), "前期日期缺口")
            floor = np.concatenate(
                [
                    minimum_budget(BLOCKS[k]["ranges"], BLOCKS[k]["lots"], BLOCKS[k]["clock"], 1.0002)[i:j]
                    for k, i, j in scope
                ]
            )
            FLOORS[alt] = np.minimum.accumulate(floor.reshape(-1, 24).min(1)[::-1])[::-1]
            for ban in [0, 1]:
                original = standard[f"{alt}-{ban}-reference"]
                initial = earlier[f"prefix-{ban}"]
                combined = np.vstack([initial, original])
                live, score = paused_days(combined, SPEC["回看"], SPEC["隔离日"], 0)
                old = standard[f"{alt}-{ban}-0-pause"]
                n = len(days)
                length = max(SPEC["回看"]) + SPEC["隔离日"]
                np.testing.assert_array_equal(live[:, n + length :], old[:, length:])
                for stop in [n + 1, n + 8, n + length, len(combined) // 2]:
                    cut = paused_days(combined[:stop], SPEC["回看"], SPEC["隔离日"], 0)
                    np.testing.assert_array_equal(cut[0], live[:, :stop])
                    np.testing.assert_array_equal(cut[1], score[:stop])
                PAUSED[alt, ban, 0] = old
                PAUSED[alt, ban, 1] = live[:, n:]
                SCORES[alt, ban] = score[n:]


def deploy(job):
    env, mm, pair, limit, ban, fraction, rule, mode, warm = job
    cfg = adjust((env, mm, pair, limit, ban, fraction, rule), 5)
    delay = int(cfg[8])
    for key in BLOCKS:
        src = INPUTS[delay, 192, key]
        alt = key[1]
        permit = restrict_hours(src[0], DATES[alt], PAUSED[alt, ban, warm][mode], SPEC["时区"], src[7])
        INPUTS[delay, 197, key] = (*src[:7], permit)
    return cfg


def primary(job):
    _, mm, pair, t, _, f, _, _, _ = job
    return mm == 0.05 and pair == 0 and t == 10.1 and f == 0.5


def evaluate(job):
    e, mm, pair, limit, ban, fraction, rule, mode, warm = job
    cfg = deploy(job)
    match = (e, mm, pair, limit, ban, mode)
    check = not warm and fraction == 0.5 and rule == 1
    reports = []
    full = []
    for alt, label, a, b, scope, months in STARTS:
        stamp = int(CONFIGS[alt][a])
        status, failed, ledger, state = account(cfg, rule, 197, alt, a, b, scope)
        metrics = score_days(stamp, ledger, state, SPEC["本金"], status, failed, SPEC["日目标"], months)
        if check and (*match, alt, label) in ORIGINAL:
            old = ORIGINAL[(*match, alt, label)]
            require(
                old.状态 == status
                and old.达标日 == metrics[14]
                and old.最长连续 == metrics[15]
                and abs(old.已结净额 - metrics[5]) < 1e-6,
                "195轮控制无法复现",
            )
        count = metrics[2]
        i = int(np.searchsorted(DATES[alt], stamp))
        policy = PAUSED[alt, ban, warm][mode, i : i + count]
        require(not ledger[:count, 5][policy].any(), "暂停时新增仓位")
        cutoff = trapped(ledger[:count], FLOORS[alt][i : i + count], np.zeros(count), cfg[0], cfg[3], cfg[2])[
            0
        ]
        reports.append([*job, alt, label, *metrics, int(policy.sum()), int(cutoff >= 0)])
        if label == "全程" and primary(job):
            full.append(([*job, alt], ledger))
        if metrics[17] or metrics[18]:
            folder = OUTPUT / "matched"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / ("-".join(map(str, (*job, alt, label))) + ".npz"), ledger=ledger)
    brief = None
    if primary(job):
        brief = np.empty((len(ROLL), len(COLS)))
        for i, (_, alt, a, b, parts) in enumerate(ROLL):
            flag, fail, days, state = account(cfg, rule, 197, alt, a, b, parts)
            brief[i] = summary(days, flag, fail, state[4])
        if check:
            np.testing.assert_array_equal(brief, SHORT[match])
    return reports, full, brief


def combinations():
    return [
        (e, m, p, t, b, f, s, i, w)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for p in SPEC["配置"]
        for t in SPEC["退出"]
        for b in (0, 1)
        if not b or m == 0.05
        for f in SPEC["复投"]
        if f == 0.5 or m == 0.05
        for s in SPEC["日损"]
        for i in SPEC["规则"]
        for w in ([0, 1] if i else [0])
    ]


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    path = OUTPUT / "proof.json"
    if path.exists():
        old = read(path)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    initialize()
    jobs = combinations()
    evaluate(next(k for k in jobs if primary(k) and k[-3:] == (1, 1, 0)))
    ready = time.monotonic()
    print("预热对照", len(jobs), ready - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        outputs = list(pool.map(evaluate, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = (
        ["环境", "维护率", "配置", "退出线", "剔除", "复投率", "日损模式", "规则", "预热"]
        + HEAD
        + ["停开日", "低于交易额"]
    )
    rows = [row for group, _, _ in outputs for row in group]
    require(len(rows) == len(STARTS) * len(jobs) and all(len(r) == len(header) for r in rows), "明细对应错误")
    write_csv(OUTPUT / "accounts.csv", header, rows)
    details = [r for _, records, _ in outputs for r in records]
    short = [(job, v[2]) for job, v in zip(jobs, outputs, strict=True) if v[2] is not None]
    grid = np.stack([v for _, v in short])
    require(grid.shape[1:] == (len(ROLL), len(COLS)), "月度起点丢失")
    np.savez_compressed(
        OUTPUT / "windows.npz",
        jobs=np.array([k for k, _ in short]),
        grid=grid,
        starts=np.array([r[:2] for r in ROLL]),
    )
    np.savez_compressed(
        OUTPUT / "examples.npz",
        jobs=np.array([j for j, _ in details]),
        ledger=np.stack([v for _, v in details]),
    )
    np.savez_compressed(
        OUTPUT / "before.npz",
        **{f"{a}-{b}-{w}": v for (a, b, w), v in PAUSED.items()},
        **{f"observed-{a}-{b}": v for (a, b), v in SCORES.items()},
    )
    files = {f: digest(OUTPUT / f) for f in ("accounts.csv", "windows.npz", "examples.npz", "before.npz")}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "matched").glob("*.npz")})
    frozen(
        path,
        {
            **meta,
            "files": files,
            "runs": len(rows),
            "passed": int(grid[:, :, -1].sum()),
            "prep": ready - start,
            "total": time.monotonic() - start,
        },
    )
    print("完整账户", len(rows), "滚动通过", int(grid[:, :, -1].sum()), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
