from pathlib import Path
import sys
import math
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from family_review import ROOT, CASES, SOURCE, validated
from mixed_positions import data, guard_plan
from reserved_factors import allocation, GROUP, verify
from paired_engine import Evidence, run, config, FIELDS
from matched_fills import Shortfall

POLICY = "239b518745991f9528b3735cabfb0e25578621952a8f5618d8b13aeabd2b5656"
CANDIDATES = ("base-relative", "regime-half")
OUTPUT = ROOT / "slow-schedule"


def pair(month, signal, phase):
    legs = {i: allocation(month, signal, phase, i, 1) for i in (0, 1)}
    proposed = guard_plan(month, phase, legs, 7)[0]
    assert legs[0][2] == proposed[2] == 6
    return legs[0][1], proposed[1]


def prepare(mo, signal, phase):
    v = mo.view
    n = mo.initial
    p = v.panel
    model = mo.models[GROUP]
    assert model["market_cycle"]["check"] == model["spec"]["members"][0]["switch"] == 72
    baseline = pair(mo, signal, phase)
    overlap = pair(mo, signal, phase + 72)
    schedule = np.arange(len(p.time) - n)
    active = (schedule >= phase) & (schedule % 6 == phase % 6)
    both = (schedule >= phase + 72) & active
    rows = []
    for uid, original, repeated in zip(CANDIDATES, baseline, overlap, strict=True):
        marks = np.flatnonzero(both)
        assert len(marks) > 12
        k = marks + n - 2
        change = np.sum(abs(original[k] - repeated[k]), axis=1)
        warm = marks >= phase + 144
        rows.append(
            [
                uid,
                utc(mo.start),
                int(both.sum()),
                int((change > 1.0e-9).sum()),
                int(warm.sum()),
                int((change[warm] > 1.0e-9).sum()),
                float(change[warm].max()),
                float(change[~warm].max()),
            ]
        )
    return baseline, active, rows


def replay(job):
    year, omit, part = job
    _, _, months, start, stop, quote, inputs = data(year, bool(omit))
    length = (stop - start) // 3600
    a, _, paths, missed, identity = validated(year, omit, "regular")
    assert missed.empty
    primary = a[a.策略.isin(CANDIDATES) & (a.复投 == 0)]
    basis = {(r.策略, int(r.启动), int(r.延迟秒)): (paths[i], int(r.成交笔数)) for i, r in primary.iterrows()}
    shapes = [
        (m.start, m.end, m.view, m.initial, (m.start - start) // 3600, (m.end - start) // 3600)
        for m in months
    ]
    source = Evidence(
        (year, omit), "regular", identity, dict(clock=np.arange(start, stop, 3600)), shapes, {}, quote
    )
    templates = {uid: config(uid, "regular") for uid in CANDIDATES}
    summaries = []
    checks = []
    assets = []
    annual = []
    missing = []
    warmup = []
    total = len(range(part, 72, 2))
    cached = np.zeros((total, 2, length // 6, 20))
    stages = np.zeros((total, length // 6), bool)
    same = np.zeros(length, dtype=bool)
    for _, _, v, n, i, j in shapes:
        assert n == 960 and v.panel.time[n] == start + i * 3600 and i % 6 == j % 6 == 0
        same[i + 72 : j] = True
    assert same.sum() == length - 72 * 12
    for block, phase in enumerate(range(part, 72, 2)):
        orders = [[], []]
        for m, (_l, _r, v, n, i, j) in zip(months, shapes, strict=True):
            weights, active, agreement = prepare(m, inputs[m.start], phase)
            slots = np.flatnonzero(active)
            buckets = (slots + i) // 6
            assert np.all((slots + i) % 6 == phase % 6) and (slots[0] == phase)
            stages[block, buckets] = True
            checks.extend([year, omit, phase, *r] for r in agreement)
            pair_amount = abs(weights[1][slots + n - 2] - weights[0][slots + n - 2]).sum(1)
            warmup.append(
                [
                    year,
                    omit,
                    phase,
                    utc(m.start),
                    len(slots),
                    int((pair_amount > 1.0e-9).sum()),
                    pair_amount.mean(),
                ]
            )
            for idx, w in enumerate(weights):
                assert w.shape == v.panel.close.shape
                cached[block, idx, buckets] = w[n - 2 + slots]
                orders[idx].append((m.start, m.end, v, w, active))
        for idx, uid in enumerate(CANDIDATES):
            portfolio = templates[uid]
            for lag in (0, 60, 180):
                entry = [year, omit, uid, phase, lag]
                try:
                    summary, net, coins, fees = run(source, orders[idx], portfolio, lag)
                except Shortfall as exc:
                    missing.append([*entry, str(exc)])
                    continue
                if phase < 6:
                    primary_path, count = basis[uid, phase, lag]
                    np.testing.assert_allclose(net, primary_path, atol=1.0e-6, rtol=0)
                    assert count == summary[10]
                prior = math.fsum(net[~same])
                continuation = math.fsum(net[same])
                assert abs(prior + continuation - net.sum()) < 1.0e-6
                summaries.append(
                    [
                        *entry,
                        *summary,
                        int(same.sum()),
                        continuation / same.sum(),
                        prior / (len(same) - same.sum()),
                        int(stages[block].sum()),
                    ]
                )
                annual.append(net)
                assets.extend([*entry, s, amount] for s, amount in coins.items())
        if block % 6 == 5:
            print(job, phase, len(summaries), len(missing), flush=True)
    assert len(summaries) + len(missing) == 216
    where = OUTPUT / f"{year}-{omit}-{part}"
    where.mkdir(exist_ok=True, parents=True)
    head = "年 剔除LAB 账户 起点 延迟 "
    files = {}
    for f, header, table in [
        (
            "summary",
            head + FIELDS + " 每月72小时后时长 72小时后每小时 前72小时每小时 首轮调仓总数",
            summaries,
        ),
        ("assets", head + "合约 净收益", assets),
        ("missing", head + "问题", missing),
        (
            "compare",
            "年 剔除LAB 起点 账户 月 同时点 有差异 预热后时点 预热后差异 预热后最大差异 预热前最大差异",
            checks,
        ),
        ("activity", "年 剔除LAB 起点 月 频次 新旧策略持仓不同 权重差", warmup),
    ]:
        path = where / (f + ".csv")
        names = header.split()
        assert all(len(r) == len(names) for r in table)
        write_csv(path, names, table)
        files[path.name] = digest(path)
    np.savez_compressed(where / "paths.npz", net=np.stack(annual), later=same)
    np.savez_compressed(where / "weights.npz", targets=cached, live=stages)
    for f in ("paths.npz", "weights.npz"):
        files[f] = digest(where / f)
    frozen(
        where / "verified.json",
        dict(
            method=POLICY,
            source=digest(Path(__file__)),
            baseline=identity,
            engine=digest(SOURCE / "paired_engine.py"),
            files=files,
            completed=len(summaries),
            failed=len(missing),
        ),
    )
    return year, omit, part, len(summaries), len(missing), sum(r[8] for r in checks)


def main(workers):
    rule = ROOT / "slow-schedule.json"
    assert digest(rule) == POLICY and all(digest(ROOT / k) == v for k, v in read(rule)["sources"].items())
    verify()
    tasks = [(y, o, i) for y, o in CASES for i in (0, 1)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as tasks_pool:
        print(list(tasks_pool.map(replay, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
