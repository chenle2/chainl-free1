from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256
from pathlib import Path
import gc
import sys
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from shared_ledger import (
    history,
    config,
    base,
    run_path,
    result,
    CASES,
    SPLIT,
    ROOT,
    FOLDER,
    SOURCE,
    REG,
    KEEP,
    STATS,
    prices,
    Shortfall,
    month_table,
)

KEY = "cdddfa6f45ac5b5494a66697a0cf7ecb32a3be3ab29c0a375139e97dda3c92c9"
CONTROL = ROOT / "capacity-sharing.json"
DIR = ROOT / "capacity-sharing"
LABEL = "年 递补 情景 启动 延迟 预算 合并编号 缺失编号 合并顺序 信号处理"
FLOW = read(CONTROL)["design"]


def build(months, phase, limit, rule, recovery):
    sha = sha256()
    schedule = []
    logs = []
    for x, y in months:
        a, b, v, large, ready = x
        other = y[3]
        allowed = y[4]
        slots = np.flatnonzero(ready)
        assert np.array_equal(slots, np.arange(phase, len(ready), 6)) and (not np.any(allowed & ~ready))
        ids = v.panel.time.searchsorted(v.panel.time[960 + slots] - 7200)
        assert np.array_equal(ids, 958 + slots)
        follows = other[ids].copy()
        available = allowed[slots].copy()
        assert not np.any(follows[~available])
        keep = 0
        if recovery == 2:
            use = (~available[1:]) & available[:-1]
            shift = np.flatnonzero(use) + 1
            follows[shift] = follows[shift - 1]
            keep = len(shift)
        due = allowed if recovery == 0 else ready
        candidate = large[ids]
        on = due[slots]
        individual = limit // 3
        assert individual * 3 == limit
        combined = (candidate * individual + follows * (2 * individual)) / limit
        pre = np.minimum(0.25, v.volume[ids] * 0.0025 / (0.98 * limit))
        if rule:
            haircut = pre if rule == 1 else pre * 3.0
            first = np.clip(candidate, -haircut, haircut)
            second = np.clip(
                follows, -(haircut if rule == 1 else pre * 1.5), haircut if rule == 1 else pre * 1.5
            )
            quantized = (first * individual + second * (2 * individual)) / limit
        else:
            quantized = combined
        actual = np.clip(quantized, -pre, pre)
        delta = abs(actual - np.clip(combined, -pre, pre)).sum(1)
        sides = abs(candidate) / 3.0 + abs(follows) * 2.0 / 3.0
        reserve = (sides - abs(combined)).sum(1)
        assert reserve.min() > -1.0e-9
        assert (
            np.isfinite(quantized).all()
            and abs(quantized).max() < 0.250001
            and abs(quantized).sum(1).max() <= 1.000001
        )
        final = np.zeros_like(large)
        final[ids[on]] = quantized[on]
        logs.append(
            [
                a,
                len(slots),
                int(on.sum()),
                int((~available).sum()),
                keep,
                int((delta[on] > 1.0e-8).sum()),
                float(delta[on].sum() * limit * 0.98),
                float(reserve[on].sum() * limit * 0.98),
            ]
        )
        sha.update(final.tobytes())
        sha.update(due.tobytes())
        schedule.append((a, b, v, final, due))
    return schedule, sha.hexdigest(), logs


def process(task):
    year, omit, tier, short = task
    folder = FOLDER / f"{tier}-{year}-{omit}"
    anchor = read(folder / "manifest.json")
    assert not anchor["failed"] and all(digest(folder / k) == v for k, v in anchor["files"].items())
    baseline = pd.read_csv(folder / "table.csv")
    with np.load(folder / "series.npz", allow_pickle=False) as z:
        reference = z["net"]
    source = history(year, omit, tier, (REG, KEEP)) if year != 2022 else None
    quote = source.quotes if source is not None else prices
    model = config(REG, tier)
    accounts = []
    problems = []
    ledgers = []
    controls = []
    monthly = []
    for phase in range(6):
        pair = list(zip(base(source, REG, phase), base(source, KEEP, phase), strict=True))
        cache = {}
        for limit in FLOW["allocations"]:
            for order, title in enumerate(FLOW["net"]):
                for missing, label in enumerate(FLOW["signal"]):
                    plan, signature, rows = build(pair, phase, limit, order, missing)
                    info = [year, omit, tier, phase, limit, order, missing]
                    monthly.extend([*info, *r] for r in rows)
                    for lag in SPLIT[tier]:
                        prefix = [year, omit, tier, phase, lag, limit, order, missing, title, label]
                        key = limit, lag, signature
                        if key not in cache:
                            try:
                                values = run_path(plan, phase, lag, dict(model, capital=limit), quote)
                                cache[key] = result(values[0])
                            except Shortfall as ex:
                                problems.append([*prefix, str(ex)])
                                if order == missing == 0:
                                    raise
                                continue
                        metrics, path = cache[key]
                        if order == missing == 0:
                            ref = 0 if limit == 7500 else 4
                            location = baseline.index[
                                (baseline.版本 == ref) & (baseline.起点 == phase) & (baseline.延迟 == lag)
                            ]
                            assert len(location) == 1
                            k = location[0]
                            np.testing.assert_allclose(path, reference[k], atol=1.0e-6, rtol=0)
                            assert (
                                abs(metrics[7] - baseline.交易成本[k]) < 1.0e-6
                                and metrics[9] == baseline.成交数[k]
                            )
                            controls.append(
                                [
                                    *prefix,
                                    float(abs(path - reference[k]).max()),
                                    float(metrics[7] - baseline.交易成本[k]),
                                ]
                            )
                        accounts.append([*prefix, *metrics])
                        ledgers.append(path)
        print(year, omit, tier, phase, len(cache), len(accounts), len(problems), flush=True)
        if short:
            return year, omit, tier, len(accounts), len(problems)
    dest = DIR / f"{tier}-{year}-{omit}"
    dest.mkdir(exist_ok=True, parents=True)
    exported = {}
    specs = [
        ("scores", LABEL + " " + STATS, accounts),
        ("failures", LABEL + " 原因", problems),
        ("control", LABEL + " 净收益误差 成本差", controls),
        (
            "forecast",
            "年 递补 情景 启动 预算 合并编号 缺失编号 月份 计划次数 有效次数 缺失次数 沿用次数 发生偏离 调整量 抵消量",
            monthly,
        ),
    ]
    for filename, labels, rows in specs:
        path = dest / (filename + ".csv")
        keys = labels.split()
        assert all(len(row) == len(keys) for row in rows)
        write_csv(path, keys, rows)
        exported[path.name] = digest(path)
    assert len(accounts) + len(problems) == 6 * 18 * len(SPLIT[tier])
    file = dest / "times.npz"
    if not file.exists():
        np.savez_compressed(file, ledger=np.stack(ledgers))
    else:
        with np.load(file, allow_pickle=False) as z:
            np.testing.assert_allclose(z["ledger"], np.stack(ledgers), atol=1.0e-8, rtol=0.0)
    exported[file.name] = digest(file)
    frozen(
        dest / "verified.json",
        dict(
            proof=KEY,
            program=digest(Path(__file__)),
            reference=digest(folder / "manifest.json"),
            base=digest(SOURCE / "shared_ledger.py"),
            files=exported,
            count=len(accounts),
            missed=len(problems),
        ),
    )
    quote.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, len(accounts), len(problems)


def main(n, mode):
    assert 1 <= n <= 7 and mode in ("sample", "full")
    assert digest(CONTROL) == KEY and all(digest(Path(k)) == h for k, h in read(CONTROL)["sources"].items())
    if mode == "sample":
        print(process((2022, 0, "pressure", True)))
        print(process((2024, 0, "regular", True)))
        return
    tasks = [(y, o, t, False) for y, o in [*CASES, (2022, 0)] for t in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(process, tasks))
    print("完整", sum(r[-2] for r in results), sum(r[-1] for r in results))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
