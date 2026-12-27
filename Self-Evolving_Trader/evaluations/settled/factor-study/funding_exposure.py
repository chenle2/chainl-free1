from __future__ import annotations
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from family_review import ROOT, CASES
from paired_engine import history, config, planned, run, store
from matched_fills import Shortfall
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.signals import changes

HOME = ROOT / "funding-drag"
PLAN = "dba9f98b725e2114d28d1e37002a8fe9cc40a68006b3ff490012f5b784bea8c5"
PROGRAMS = (
    "保持原计划",
    "高费用空头减半",
    "取消高费用空头",
    "两周期都付费再减半",
    "高费用且价格上涨再减半",
    "全部空头按比例缩减",
    "全组合按比例缩减",
    "分配给低费用原有空头",
)


def schedule(y, o, tier, folder, source, participants):
    payload = source.proposal
    clocks = payload["clock"]
    symbols = payload["symbols"]
    positions = payload["targets"]
    names = ("regime-half", "relative-ratio-buffer", "ridge-short")
    terms = np.zeros((len(clocks), 20, 3))
    records = []
    for start, end, view, n, k, stop in source.months:
        panel = view.panel
        prior = np.arange(n, len(panel.time)) - 2
        total = np.cumsum(panel.funding / panel.open, axis=0)
        daily = changes(total, 24)
        short = changes(total, 6)
        change = changes(np.log(panel.close), 24)
        assert np.array_equal(panel.time[prior] + 7200, clocks[k:stop])
        values = np.stack([daily[prior], short[prior], change[prior]], axis=2)
        assert values.shape == (stop - k, 20, 3) and np.isfinite(values).all()
        terms[k:stop] = values
        actual = np.arange(n, len(panel.time) - 6)
        chosen = actual - 2
        leg = np.cumsum(panel.funding, axis=0)
        paid = (leg[actual + 6] - leg[actual]) / panel.open[actual]
        advance = panel.close[actual + 5] / panel.open[actual] - 1
        for uid in participants:
            idx = names.index(uid)
            weights = positions[k : stop - 6, idx]
            active = payload["seen"][k : stop - 6, idx]
            rows, cols = np.where((weights < 0.0) & active[:, None])
            for i, j in zip(rows, cols, strict=True):
                point = int(actual[i])
                known = int(chosen[i])
                clock = int(panel.time[point])
                assert clock == int(clocks[k + i]) and panel.time[known] + 7200 == clock
                assert panel.symbols[j] == symbols[k + i, j]
                if not view.live[point : point + 7, j].all():
                    continue
                value = float(daily[known, j])
                if value >= -0.001:
                    continue
                records.append(
                    [
                        y,
                        o,
                        tier,
                        uid,
                        utc(clock),
                        int(i % 6),
                        panel.symbols[j],
                        float(weights[i, j]),
                        value,
                        float(short[known, j]),
                        float(change[known, j]),
                        float(paid[i, j]),
                        float(advance[i, j]),
                        float(paid[i, j] - advance[i, j]),
                    ]
                )
    path = folder / "expensive.csv"
    write_csv(
        path,
        "年 剔除LAB 情景 账户 时点 起点 合约 目标权重 一日已知费率 六小时已知费率 价格变化 后续六小时费率 后续六小时价格变动 空头毛收益率".split(),
        records,
    )
    return terms, names, digest(path)


def allocate(base, signals, mode):
    if mode == 0:
        return base.copy()
    source = base.copy()
    mask = (base < 0.0) & (signals[:, :, 0] < -0.001)
    if mode == 3:
        mask &= signals[:, :, 1] < 0.0
    if mode == 4:
        mask &= signals[:, :, 2] > 0.0
    amount = np.where(mask, -base, 0.0)
    removed = amount.sum(1, keepdims=True) * (0.5 if mode != 2 else 1.0)
    short = np.maximum(0.0, -base)
    if mode == 5:
        source += short * (removed / np.maximum(short.sum(1, keepdims=True), 1.0e-10))
    elif mode == 6:
        source *= 1.0 - removed / np.maximum(abs(base).sum(1, keepdims=True), 1.0e-10)
    else:
        source[mask] *= 0.0 if mode == 2 else 0.5
        if mode == 7:
            eligible = (base < 0.0) & (~mask)
            capacity = np.where(eligible, np.maximum(0.0, 0.25 + base), 0.0)
            share = np.minimum(1.0, removed / np.maximum(capacity.sum(1, keepdims=True), 1.0e-10))
            source -= capacity * share
    assert np.isfinite(source).all() and abs(source).max() <= 0.250001
    assert np.all(base * source >= -1.0e-8) and np.all(abs(source).sum(1) <= abs(base).sum(1) + 1.0e-7)
    assert np.allclose(source[~mask.any(1)], base[~mask.any(1)], rtol=0, atol=1.0e-10)
    if mode in (1, 2, 3, 4, 5, 6):
        np.testing.assert_allclose(abs(source - base).sum(1), removed[:, 0], rtol=0, atol=1.0e-8)
    return source


def evaluate(job):
    y, o, tier, participants = job
    source = history(y, o, tier, participants)
    folder = HOME / f"{tier}-{y}-{o}"
    folder.mkdir(exist_ok=True, parents=True)
    signals, names, events = schedule(y, o, tier, folder, source, participants)
    rows = []
    missing = []
    assets = []
    hourly = []
    fees = []
    changes_checked = []
    options = (0, 60, 180) if tier == "regular" else (180, 600)
    for uid in participants:
        model = config(uid, tier)
        index = names.index(uid)
        base = source.proposal["targets"][:, index]
        live = source.proposal["seen"][:, index]
        for mode, label in enumerate(PROGRAMS):
            goal = allocate(base, signals, mode)
            motion = abs(goal - base).sum(1)
            for phase in range(6):
                plan = planned(source.months, phase, goal, live)
                for lag in options:
                    tag = [y, o, tier, uid, phase, lag, mode, label]
                    try:
                        detail, net, coins, monthly = run(source, plan, model, lag)
                    except Shortfall as e:
                        missing.append([*tag, str(e)])
                        continue
                    reference, n, fee, identity = source.reference[uid, phase, lag]
                    if not mode:
                        np.testing.assert_allclose(net, reference, atol=1.0e-6, rtol=0)
                        assert detail[10] == n and abs(detail[7] - fee) < 1.0e-6
                    rows.append([*tag, *detail])
                    assets.extend([*tag, s, x] for s, x in coins.items())
                    fees.extend([*tag, *r] for r in monthly)
                    hourly.append(net)
                marks = np.arange(phase, len(base), 6)
                keep = live[marks]
                actual = motion[marks[keep]]
                changes_checked.append(
                    [uid, phase, mode, len(actual), int((actual > 1.0e-7).sum()), math.fsum(actual)]
                )
            print(job[:3], uid, mode, len(rows), len(missing), flush=True)
    target = folder / "movement.csv"
    write_csv(target, "策略 起点 方式 有效时段 改变时段 目标变化".split(), changes_checked)
    assert len(rows) + len(missing) == len(participants) * len(PROGRAMS) * 6 * len(options)
    store(
        folder,
        source,
        PLAN,
        Path(__file__),
        "年 剔除LAB 情景 策略 起点 延迟 方式 方案",
        rows,
        missing,
        assets,
        hourly,
        fees,
    )
    frozen(
        folder / "extras.json",
        dict(evidence=digest(folder / "verified.json"), known=events, changed=digest(target)),
    )
    return y, o, tier, len(rows), len(missing)


def main(n):
    p = ROOT / "funding-drag.json"
    spec = read(p)
    assert digest(p) == PLAN and all(digest(ROOT / k) == v for k, v in spec["sources"].items())
    jobs = [(y, o, tier, spec["accounts"]) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(evaluate, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
