from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import sys
import time
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pilot_exposure_context import (
    setup,
    settings,
    portion,
    MASK,
    BASE,
    QUEUE,
    run,
    F,
    multiplier,
    DEST as PRIOR,
)
from feedback_market_sources import restored, DEST as RECORDS

DEST = HOME / "observed-cost-132"
PLAN = DEST.with_suffix(".json")
KEY = "71bf672787661a5cb8a98fb1cff015845ff88348134ea5c63e98bcb966a58f15"
SPEC = read(PLAN)["design"]
MEASURES = {}
REFERENCE = {}


def observed():
    label = SPEC["样本名"]
    src, received = restored(label)
    session = [
        r
        for r in src["venue"]
        if r["kind"] == "已结算" and r.get("purpose") == "流程" and r["time"] <= SPEC["估计截止"] * 1000
    ]
    assert len(session) == 2 and all(
        v["name"] == "ENAUSDT" and v["net"] and len(v["fills"]) >= 2 for v in session
    )
    amount = sum(float(z["quote"]) for v in session for z in v["fills"])
    fees = sum(float(v["fee"]) for v in session)
    gross = -sum(float(v["pnl"]) for v in session)
    half_tick = sum(float(z["filled"]) * 0.00005 for v in session for z in v["fills"])
    ratio = 10000.0 / amount
    assert abs(ratio * fees - 5.0) < 1.0e-6 and 0 < half_tick < gross
    return dict(
        label=label,
        captured=received,
        report=digest(RECORDS / label / "collected.json"),
        gross=gross,
        amount=amount,
        commission=fees * ratio,
        half_tick=half_tick * ratio,
        increment=max(0.0, (gross - half_tick) * ratio),
        tests=len(session),
    )


def initialize():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    MEASURES.update(observed())
    assert read(PRIOR / "proof.json")["files"]["profiles.csv"] == digest(PRIOR / "profiles.csv")
    for r in tab(PRIOR / "profiles.csv").itertuples():
        if r.高费用 or r.反向 or (r.规则 != 0 and (r.规则 != 9 or r.窗口 != 6)):
            continue
        REFERENCE[r.上限, r.规则, r.剔除, r.起始年, r.递补] = (
            r.净收益,
            r.回撤,
            r.最大日损,
            r.开仓,
            r.停机,
            r.手续费,
            r.资金费,
        )


def segment(key, task, state):
    mult, feature, section, delay, volume, wait, extra, fee = task
    args = list(portion(key, 0, 12))
    removed = MASK[key, section]
    args[6] = np.where(removed, 0.0, args[6])
    settings_now = settings((2, 24, delay, 0, wait))
    if fee >= 0.0:
        settings_now[3] = MEASURES["commission"] if fee == 0.0 else fee
        settings_now[4] = MEASURES["increment"] + extra
    settings_now[8] = volume
    factors = multiplier(F[key, 6], 9, False) if feature == 9 else np.ones_like(args[6])
    margin = np.zeros(20)
    margin[0] = 100.0
    margin[10:15] = BASE["缓冲"]
    facts = np.zeros(15)
    entry_mode = 0 if mult == 1.0 else 2
    code, t, final, pnl, info, curve, counts, _ = run(
        *args,
        settings_now,
        *state,
        False,
        1.0,
        mult,
        margin,
        True,
        entry_mode,
        1,
        facts,
        QUEUE[key][1],
        1,
        False,
        factors,
    )
    if code:
        raise RuntimeError((task, key, code, t))
    assert (
        abs(final - pnl.sum() - state[0]) < 1.0e-6
        and np.nanmin(curve) > 0.0
        and abs(final - info[-1, 13]) < 1.0e-6
    )
    assert np.all(pnl[removed] == 0.0) and margin[18] == 0 and not facts[8]
    np.testing.assert_allclose(info[:, 1] - info[:, 0], pnl.sum(1), rtol=0.0, atol=1.0e-6)
    meta = [
        info[:, 9].max(),
        info[:, 7].sum(),
        counts[16],
        info[:, 2].sum(),
        info[:, 3].sum(),
        facts[2],
        counts[2],
        counts[3],
        counts[4],
        info[:, 4].sum(),
        info[:, 5].sum(),
        counts[10],
        counts[6],
        margin[0],
        margin[8],
    ]
    return (
        (final, int(info[-1, 14]), info[-1, 15], bool(info[-1, 10])),
        pnl.sum(1).reshape(-1, 24).sum(1),
        curve,
        meta,
    )


def trial(task):
    size, feature, section, delay, volume, wait, extra, fee = task
    reports = []
    checks = []
    curves = []
    prior = None
    for year, o in ((2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
        if year <= 2023:
            state = (80.0, -1, 80.0, False)
            tape = [np.array([80.0])]
            days = []
            stats = []
        if o:
            assert prior is not None
            state, tape, days, stats = prior
        if year == 2026 and not o:
            prior = (state, list(tape), list(days), list(stats))
        state, day, nav, info = segment((year, o), task, state)
        tape.append(nav)
        days.append(day)
        stats.append(info)
        if year not in (2022, 2026):
            continue
        values = np.concatenate(tape)
        series = np.concatenate(days)
        total = state[0] - 80.0
        hours = 24 * len(series)
        assert len(values) == hours * 60 + 1 and abs(total - series.sum()) < 1.0e-6
        loss = 100.0 * np.nanmax(1 - values / np.fmax.accumulate(values))
        worst = 100.0 * np.nanmin(values[1440:] / values[:-1440] - 1.0)
        shape = np.asarray(stats)
        sums = shape.sum(0)
        sums[0] = shape[:, 0].max()
        sums[13] = shape[:, 13].min()
        sums[14] = shape[:, 14].max()
        y = 2022 if year == 2022 else 2023
        label = [*task, y, o]
        if fee < 0.0:
            diff = np.subtract([total, loss, *sums[:5]], REFERENCE[size, feature, section, y, o])
            assert np.max(abs(diff)) < 1.0e-6
            checks.append([*label, *diff])
        reports.append(
            [*label, hours, total, total / hours, loss, worst, *sums, total - np.sort(series)[-10:].sum()]
        )
        if year == 2026:
            curves.append(series)
    return reports, checks, np.stack(curves)


def main(n):
    t = time.monotonic()
    initialize()
    trials = [(float(x), 0) for x in SPEC["仓位"]] + [(2.0, 9)]
    scenarios = [(15, 0.01, 1, 0.0, -1.0)] + [
        (delay, vol, wait, float(basis), fee)
        for delay in SPEC["入场"]
        for vol in SPEC["成交占比"]
        for wait in SPEC["保护延迟"]
        for basis in SPEC["额外滑点"]
        for fee in (0.0, 7.5)
    ]
    jobs = [
        (mult, feature, section, *env)
        for mult, feature in trials
        for section in SPEC["剔除"]
        for env in scenarios
    ]
    results = {jobs[0]: trial(jobs[0])}
    print("实际交易成本", MEASURES, len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        ongoing = {pool.submit(trial, j): j for j in jobs[1:]}
        for f in as_completed(ongoing):
            results[ongoing[f]] = f.result()
            if len(results) % 250 == 0:
                print(len(results), time.monotonic() - t, flush=True)
    summary, checks = ([r for j in jobs for r in results[j][idx]] for idx in [0, 1])
    base = "上限 规则 剔除 入场 参与 止损等待 追加成本 费用标志 起始年 递补 "
    totals = (
        base
        + "小时 净收益 每小时 回撤 最差日 最大日损 开仓 停机 手续费 资金费 风险拒绝 价格拒绝 数量拒绝 额度限制 开仓额 平仓额 止损 缺失分钟 最低余量 最高暴露 去十日"
    )
    compare = base + "净收益差 回撤差 日损差 开仓差 停机差 手续差 资金费差"
    DEST.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, names, rows in [("profiles", totals, summary), ("checks", compare, checks)]:
        assert all(len(v) == len(names.split()) for v in rows)
        file = DEST / (name + ".csv")
        write_csv(file, names.split(), rows)
        out[file.name] = digest(file)
    path = DEST / "daily.npz"
    np.savez_compressed(path, settings=np.asarray(jobs), days=np.stack([results[k][2] for k in jobs]))
    out[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            observation=MEASURES,
            files=out,
            elapsed=time.monotonic() - t,
        ),
    )
    print("实测费用压力", len(summary), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
