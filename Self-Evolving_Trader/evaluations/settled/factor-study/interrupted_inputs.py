from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
import math
import sys
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from paired_engine import history, config, Windowed
from route_features import history as readings
from family_review import ROOT, CASES
from family_coverage import participant
from pace_study import compile_grid, PROGRAMS
from cash_replay_2022 import calendar, delivery, settlement, SPLIT
from normalized_2022 import prices
from loss_engine import tracked
from matched_fills import Shortfall

DESIGN = ROOT / "missing-position-exit.json"
POLICY = "9360393c1040030ca24faac9de3650a349065e2926c511924ebf0edc88eb516a"
DEST = ROOT / "missing-position-exit"
MODEL = "relative-ratio-buffer"
SIZES = ROOT / "capacity-check"
EARLY = ROOT / "stress-2022/sizing"


def control(y, omit, tier):
    cases = {}
    for lag in SPLIT[tier]:
        is_old = y == 2022
        prefix = EARLY if is_old else SIZES / f"{tier}-{lag}"
        proof = read(prefix / ("registry.json" if is_old else "summary.json"))
        refs = proof["files"] if is_old else proof["data"]
        assert all(digest(prefix / k) == v for k, v in refs.items())
        frame = pd.read_csv(prefix / "accounts.csv")
        if is_old:
            with np.load(prefix / "roll.npz", allow_pickle=False) as f:
                flow = f["net"]
            active = frame[
                (frame.策略 == MODEL) & (frame.情景 == tier) & (frame.延迟 == lag) & (frame.资金上限 == 5000)
            ]
            for i, r in active.iterrows():
                cases[int(r.启动), lag] = flow[i].copy(), int(r.成交数), float(r.交易成本)
        else:
            active = frame[
                (frame.策略 == MODEL)
                & (frame.年 == y)
                & (frame.剔除LAB == omit)
                & (frame.跨年 == 0)
                & (frame.上限 == 5000)
                & (frame.本金 == 10000)
            ]
            with np.load(prefix / "hours.npz", allow_pickle=False) as f:
                values = f["values"]
                offset = f["offsets"]
            for i, r in active.iterrows():
                cases[int(r.起点), lag] = (
                    values[offset[i] : offset[i + 1]].copy(),
                    int(r.成交数),
                    float(r.交易成本),
                )
    assert len(cases) == 6 * len(SPLIT[tier])
    return cases


def inputs(y, o, tier):
    if y == 2022:
        return None, None, prices
    source = history(y, o, tier, (MODEL,))
    obs = [readings(SimpleNamespace(view=v), y) for _, _, v, *_ in source.months]
    return source, obs, source.quotes


def scheduled(y, phase, span, source, obs):
    direct = participant(MODEL)
    if y == 2022:
        assert span == 0
        px = settlement()[0]
        return [
            (a, b, delivery(v, px), signal, allowed) for a, b, v, signal, allowed, _ in calendar(MODEL, phase)
        ]
    result = []
    for (a, b, v, n, lo, hi), samples in zip(source.months, obs, strict=True):
        grid = np.arange(phase, hi - lo, 6)
        cutoff = n + grid - 2
        top = samples[:, :, 3].copy()
        retail = samples[:, :, 4].copy()
        if span:
            erase = (grid >= 14 * 24) & (grid < 14 * 24 + span)
            assert erase.sum() == span // 6
            top[cutoff[erase]] = np.nan
            retail[cutoff[erase]] = np.nan
        weights, seen, invalid = compile_grid(top, retail, v, n, phase, direct, PROGRAMS[MODEL])
        assert seen.sum() + len(invalid) == len(grid)
        if not span:
            np.testing.assert_array_equal(source.proposal["seen"][lo:hi, 1][grid], seen[grid])
            np.testing.assert_allclose(
                source.proposal["targets"][lo:hi, 1][grid], weights[cutoff], rtol=0.0, atol=1.0e-9
            )
        else:
            assert not seen[grid[erase]].any()
        result.append((a, b, v, weights, seen))
    return result


def apply(periods, phase, version):
    plans = []
    for a, b, view, weights, seen in periods:
        result = seen.copy()
        action = np.zeros(len(seen), dtype=bool)
        missing = np.zeros_like(action)
        count = 0
        for slot in range(phase, len(seen), 6):
            if seen[slot]:
                count = 0
                continue
            count += 1
            missing[slot] = True
            if version and count >= version:
                assert not weights[960 + slot - 2].any()
                action[slot] = True
                result[slot] = True
        stale = np.zeros_like(action)
        for i in np.flatnonzero(missing):
            stale[i : i + 6] = True
        plans.append((a, b, view, weights, result, action, missing, stale))
    return plans


def replay(periods, model, phase, lag, quote):
    venue = Windowed(lag, model["scenario"]["costs"], quote)
    venue.ends = {utc(a)[:7]: b for a, b, *_ in periods}
    start = 10000.0
    ledger = []
    snapshots = []
    fees = 0.0
    reshaped = []
    for a, b, v, weights, live, action, missing, stale in periods:
        records, trades, assets, inventory, net = tracked(v, model, a, b, weights, live, venue, phase, start)
        assert len(records) == len(live) == (b - a) // 3600
        values = np.array([x[1] for x in records])
        gross = np.array([x[3] for x in records])
        np.testing.assert_allclose(net.sum(1), values, atol=1.0e-6, rtol=0)
        assert abs(values.sum() - math.fsum(assets.values())) < 1.0e-6
        start = records[-1][2]
        amount = math.fsum(x[4] for x in trades)
        fees += amount
        ledger.extend(records)
        held = abs(inventory).sum(1) > 1.0e-8
        was = np.r_[False, held[:-1]]
        snapshots.append(
            [
                utc(a)[:7],
                len(live),
                values.sum(),
                missing.sum(),
                (was & missing).sum(),
                (was & action).sum(),
                stale.sum(),
                (held & stale).sum(),
                (held & action).sum(),
                values[stale].sum(),
                values[~stale].sum(),
                gross[stale].sum(),
                amount,
                len(trades),
            ]
        )
        reshaped.append(stale)
    pnl = np.array([r[1] for r in ledger])
    nav = np.r_[0.0, pnl.cumsum()] + 10000.0
    assert nav.min() > 0 and abs(nav[-1] - start) < 1.0e-6 and not venue.tally["estimated"]
    risk = 100 * (1.0 - nav / np.maximum.accumulate(nav)).max()
    mask = np.concatenate(reshaped)
    data = [
        len(pnl),
        pnl.sum(),
        pnl.mean(),
        risk,
        pnl.reshape(-1, 24).sum(1).min(),
        pnl.min(),
        fees,
        math.fsum(r[5] for r in ledger),
        len(venue.records),
        venue.tally["部分"],
        venue.tally["未成交"],
        int(mask.sum()),
        pnl[mask].sum(),
        pnl[~mask].sum(),
        *(int(sum(row[j] for row in snapshots)) for j in (3, 4, 5, 7, 8)),
    ]
    return pnl, data, snapshots


def job(args):
    y, o, tier, pilot = args
    baseline = control(y, o, tier)
    src, samples, q = inputs(y, o, tier)
    spec = read(DESIGN)["design"]
    params = dict(config(MODEL, tier), capital=spec["budget"])
    rows = []
    months = []
    failures = []
    series = []
    for phase in range(6):
        for span in [0] if y == 2022 else spec["periods"]:
            calendar_here = scheduled(y, phase, span, src, samples)
            for version, title in enumerate(spec["types"]):
                entries = apply(calendar_here, phase, version)
                for delay in SPLIT[tier]:
                    prefix = [y, o, tier, phase, delay, span, version, title]
                    try:
                        curve, stats, history_rows = replay(entries, params, phase, delay, q)
                    except Shortfall as err:
                        failures.append([*prefix, str(err)])
                        if version == span == 0:
                            raise
                        continue
                    if version == span == 0:
                        ref, events, fees = baseline[phase, delay]
                        np.testing.assert_allclose(ref, curve, atol=1.0e-6, rtol=0.0)
                        assert stats[8] == events and abs(stats[6] - fees) < 1.0e-6
                    rows.append([*prefix, *stats])
                    months.extend([*prefix, *v] for v in history_rows)
                    series.append(curve)
            if pilot and (span == 6 or y == 2022):
                return args, len(rows), len(failures)
        print(y, o, tier, phase, len(rows), len(failures), flush=True)
    folder = DEST / f"{tier}-{y}-{o}"
    folder.mkdir(parents=True, exist_ok=True)
    columns = "年 剔除LAB 情景 启动 延迟 中断小时 版本 方案"
    files = {}
    for name, terms, items in [
        (
            "roll",
            "小时 净收益 每小时 最大回撤 最差日 最差小时 成本 资金费净支出 成交数 部分 未成交 缺数时长 缺数期间净收益 有数据及等待期间净收益 计划缺数 持仓缺数 发出清仓 缺数持仓小时 仓位未清",
            rows,
        ),
        (
            "pieces",
            "月份 时长 净收益 计划缺数 持仓缺数 发出清仓 缺数时长 缺数持仓小时 仓位未清 缺数期间净收益 有数据及等待期间净收益 缺数持仓总和 成本 成交数",
            months,
        ),
        ("lost", "原因", failures),
    ]:
        f = folder / (name + ".csv")
        header = (columns + " " + terms).split()
        assert all(len(r) == len(header) for r in items), (name, len(header), len(items[0]))
        write_csv(f, header, items)
        files[f.name] = digest(f)
    path = folder / "ledger.npz"
    if not path.exists():
        np.savez_compressed(path, pnl=np.stack(series))
    else:
        with np.load(path, allow_pickle=False) as p:
            np.testing.assert_allclose(np.stack(series), p["pnl"], atol=1.0e-8, rtol=0)
    files[path.name] = digest(path)
    frozen(
        folder / "manifest.json",
        dict(
            plan=POLICY, source=digest(Path(__file__)), files=files, completed=len(rows), failed=len(failures)
        ),
    )
    return args, len(rows), len(failures)


def main(n, mode):
    assert 1 <= n <= 8 and mode in ("pilot", "full")
    assert digest(DESIGN) == POLICY and all(digest(Path(k)) == v for k, v in read(DESIGN)["sources"].items())
    if mode == "pilot":
        print(job((2022, 0, "pressure", True)))
        print(job((2024, 0, "regular", True)))
        return
    jobs = [(y, o, t, False) for y, o in [*CASES, (2022, 0)] for t in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        complete = list(pool.map(job, jobs))
    print("完成", sum(r[1] for r in complete), sum(r[2] for r in complete))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
