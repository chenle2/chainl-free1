from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import gc
import sys
import numpy as np
import pandas as pd
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from shared_ledger import (
    REG,
    KEEP,
    config,
    table,
    prices,
    SPLIT,
    CASES,
    history,
    run_path,
    result,
    STATS,
    month_table,
    Shortfall,
    FOLDER,
)
from conditional_allocation import tag, learn, combine, check, KEY, DIR, LABELS, SIGNALS

BEFORE = {0: 0, 2: 1, 3: 2, 4: 3}
LABEL = "年 递补 情景 起点 延迟"


def source_data(y, o, tier):
    folder = FOLDER / f"{tier}-{y}-{o}"
    proof = folder / "manifest.json"
    manifest = read(proof)
    assert not sum(1 for f, h in manifest["files"].items() if digest(folder / f) != h)
    rows = pd.read_csv(folder / "table.csv")
    with np.load(folder / "series.npz", allow_pickle=False) as data:
        tracks = data["net"]
    expected = {
        (int(r.版本), int(r.起点), int(r.延迟)): (tracks[i].copy(), r.交易成本, r.成交数)
        for i, r in rows.iterrows()
        if r.版本 in BEFORE.values()
    }
    return digest(proof), expected


def run(job):
    year, omit, tier, pilot = job
    old, reference = source_data(year, omit, tier)
    source = history(year, omit, tier, (REG, KEEP)) if year != 2022 else None
    quotes = prices if source is None else source.quotes
    settings = dict(config(REG, tier), capital=7500)
    profiles = []
    ledgers = []
    failed = []
    cases = []
    checks = []
    explanations = []
    for phase in range(6):
        group = table(source, phase)
        short, long = group[2], group[3]
        timing = tag(short, long)
        for lag in SPLIT[tier]:
            prefix = [year, omit, tier, phase, lag]
            series = {}
            policies = None
            for version, title in enumerate(LABELS):
                label = [*prefix, version, title]
                if version == 5:
                    signals, policies = learn(timing, series[2], series[1])
                    cases.extend([*prefix, *r] for r in signals)
                schedule = (
                    group[BEFORE[version]] if version in BEFORE else combine(short, long, policies, version)
                )
                try:
                    details, exposure, venue = run_path(schedule, phase, lag, settings, quotes)
                    metrics, path = result(details)
                except Shortfall as issue:
                    failed.append([*label, str(issue)])
                    if version <= 4:
                        raise
                    continue
                if version in BEFORE:
                    net, fees, count = reference[BEFORE[version], phase, lag]
                    np.testing.assert_allclose(net, path, rtol=0.0, atol=1.0e-6)
                    assert abs(fees - metrics[7]) < 1.0e-6 and count == metrics[9]
                    checks.append([*prefix, version, float(abs(net - path).max()), metrics[7] - fees])
                series[version] = path
                full = details["table"]
                assert np.isfinite(full).all() and full.shape == (len(path), 14)
                segments = np.full(len(path), -3, dtype=int)
                mix = np.zeros(len(path))
                for t, until, known, total, sa, sb, pa, pb, state, i in timing:
                    index = slice(i, i + min(6, (until - t) // 3600))
                    segments[index] = state
                    if version <= 4:
                        mix[index] = [1 / 3, 1 / 6, 1 / 2, 1.0, 0.0][version]
                    else:
                        mix[index] = policies[t][version - 5]
                used = segments != -3
                avg = mix[used].mean()
                profiles.append([*label, *metrics, avg, np.mean(abs(full[:, 8])), path.std(ddof=1)])
                ledgers.append(path)
                for code in range(-3, 2):
                    active = segments == code
                    explanations.append(
                        [*label, code, int(active.sum()), float(mix[active].sum()), *full[active, :7].sum(0)]
                    )
            if pilot:
                return prefix, len(profiles), len(cases), len(failed), len(checks)
        print(year, omit, tier, phase, len(profiles), len(cases), len(failed), flush=True)
    folder = DIR / f"{tier}-{year}-{omit}"
    folder.mkdir(exist_ok=True, parents=True)
    refs = {}
    for file, fields, items in (
        ("controls", LABEL + " 版本 最大误差 成本差", checks),
        ("profiles", LABEL + " 版本 方案 " + STATS + " 平均反弹份额 平均净敞口绝对值 小时波动", profiles),
        ("failed", LABEL + " 版本 方案 失败原因", failed),
        ("learning", LABEL + " " + SIGNALS, cases),
        (
            "parts",
            LABEL + " 版本 方案 状态 小时 反弹份额合计 方向 选币 仓位 成本 资金费 退出准备 净收益",
            explanations,
        ),
    ):
        f = folder / (file + ".csv")
        names = fields.split()
        assert all(len(r) == len(names) for r in items), (file, len(names), len(items[0]))
        write_csv(f, names, items)
        refs[f.name] = digest(f)
    series = folder / "hours.npz"
    if series.exists():
        with np.load(series, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(ledgers), atol=1.0e-7, rtol=0.0)
    else:
        np.savez_compressed(series, net=np.stack(ledgers))
    refs[series.name] = digest(series)
    assert len(profiles) + len(failed) == 6 * len(SPLIT[tier]) * len(LABELS)
    frozen(
        folder / "verified.json",
        dict(
            terms=KEY,
            previous=old,
            code=digest(Path(__file__)),
            inputs=digest(Path(__file__).with_name("conditional_allocation.py")),
            valid=len(profiles),
            failed=len(failed),
            files=refs,
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, len(profiles), len(cases), len(failed)


def main(n, mode):
    check()
    assert 1 <= n <= 5 and mode in ("pilot", "full")
    if mode == "pilot":
        for item in ((2022, 0, "pressure", True), (2024, 0, "regular", True)):
            print(run(item), flush=True)
        return
    tasks = [(year, o, tier, False) for year, o in [*CASES, (2022, 0)] for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as executor:
        results = list(executor.map(run, tasks))
    print(sum(r[3] for r in results), sum(r[4] for r in results), sum(r[5] for r in results))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
