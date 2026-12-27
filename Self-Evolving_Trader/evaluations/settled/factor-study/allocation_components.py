from __future__ import annotations
from pathlib import Path
import sys
import time
import gc
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from shared_ledger import (
    history,
    table,
    config,
    prices,
    REG,
    KEEP,
    ROOT,
    CASES,
    SPLIT,
    STATS,
    Shortfall,
    month_table,
)
from equal_exposure import measure, SIZE

KEY = "901dbbafc35912a7862c00802d08f533e3634a8298acf714c463d144c0411f50"
PLAN = ROOT / "allocation-components.json"
HOME = ROOT / "allocation-components"
LABELS = read(PLAN)["design"]["versions"]
PREV = ROOT / "allocation-timing"
MATCH = read(PREV / "result.json")
PREFIX = "年 递补 费用 启动 延迟"


def equalize(a, b, limit, volume):
    both = np.stack((a, b))
    cap = np.minimum(volume * 0.0025, limit * 0.25)
    targets = np.clip(both * limit, -cap, cap)
    buy = np.maximum(targets, 0.0).sum(axis=2)
    sell = np.maximum(-targets, 0.0).sum(axis=2)
    pos = buy.min(0)
    neg = sell.min(0)
    upward = pos / np.maximum(buy, 1.0e-12)
    downward = neg / np.maximum(sell, 1.0e-12)
    fixed = (
        np.maximum(targets, 0.0) * upward[:, :, None] + np.minimum(targets, 0.0) * downward[:, :, None]
    ) / limit
    amount = (abs(fixed) * limit).sum(2)
    net = fixed.sum(2) * limit
    np.testing.assert_allclose(amount[0], amount[1], atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(net[0], net[1], atol=1.0e-6, rtol=0)
    assert (
        (abs(fixed) <= 0.250001).all()
        and (amount <= limit + 1.0e-6).all()
        and (abs(fixed * limit) <= cap + 1.0e-6).all()
    )
    return fixed, buy, sell, pos, neg


def plans(groups):
    pair = [[] for _ in LABELS]
    tally = []
    for old, alpha, beta in zip(groups[0], groups[2], groups[3], strict=True):
        first, end, v, a, active = old
        assert np.array_equal(active, alpha[4]) and np.array_equal(active, beta[4])
        b = 0.375 * alpha[3] + 0.625 * beta[3]
        rows = np.flatnonzero(active) + 958
        cut, up, down, buy, sell = equalize(a[rows], b[rows], 0.98 * SIZE, v.volume[rows])
        left, right = a.copy(), b.copy()
        left[rows] = cut[0]
        right[rows] = cut[1]
        for j, i in enumerate(rows):
            tally.append(
                [
                    int(v.panel.time[i + 2]),
                    int(v.panel.time[i] + 3600),
                    up[0, j],
                    down[0, j],
                    up[1, j],
                    down[1, j],
                    buy[j],
                    sell[j],
                ]
            )
        for arm, array in enumerate((a, b, left, right, a, b)):
            pair[arm].append((first, end, v, array, active))
    return pair, tally


def records(key):
    folder = PREV / key
    f = folder / "receipt.json"
    data = read(f)
    assert digest(f) == MATCH["receipts"][key]
    assert all(digest(folder / p) == v for p, v in data["tables"].items())
    df = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    with np.load(folder / "ledgers.npz", allow_pickle=False) as z:
        net = z["net"]
    columns = STATS.split() + ["平均净敞口绝对值", "总成交额", "小时标准差", "资金上限"]
    result = {}
    for i, row in df[df.版本.isin([0, 2])].iterrows():
        result[int(row.启动), int(row.延迟), int(row.版本) // 2] = row[columns].tolist(), net[i]
    return result


def run(job):
    y, o, tier, first, stop = job
    started = time.perf_counter()
    source = history(y, o, tier, (REG, KEEP)) if y != 2022 else None
    quote = prices if y == 2022 else source.quotes
    model = config(REG, tier)
    expected = records(f"{tier}-{y}-{o}")
    holdings = []
    outcomes = []
    paths = []
    verification = []
    errors = []
    for phase in range(first, stop):
        setup, decisions = plans(table(source, phase))
        holdings.extend([y, o, tier, phase, *r] for r in decisions)
        for lag in SPLIT[tier]:
            for arm, title in enumerate(LABELS):
                prior = arm < 2
                cap = SIZE if arm < 4 else SIZE * 8.0 / 9.0
                base = [y, o, tier, phase, lag, arm]
                if prior:
                    metrics, net = expected[phase, lag, arm]
                    if phase == 0 and lag == SPLIT[tier][0] and arm == 1:
                        rechecked, replayed = measure(setup[arm], phase, lag, model, quote, cap)
                        np.testing.assert_allclose(metrics, rechecked, rtol=0, atol=1.0e-6)
                        np.testing.assert_allclose(net, replayed, rtol=0, atol=1.0e-6)
                        verification.append(
                            [
                                *base,
                                float(abs(net - replayed).max()),
                                float(abs(np.asarray(metrics) - rechecked).max()),
                            ]
                        )
                else:
                    try:
                        metrics, net = measure(setup[arm], phase, lag, model, quote, cap)
                    except Shortfall as err:
                        errors.append([*base, str(err)])
                        continue
                assert abs(metrics[-1] - cap) < 1e-6
                outcomes.append([*base, title, int(prior), *metrics])
                paths.append(net)
    quote.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return job, holdings, outcomes, paths, verification, errors, time.perf_counter() - started


def save(records, key):
    y, o, tier = key
    order = sorted(records, key=lambda row: row[0][3])
    totals = [[] for n in range(5)]
    for row in order:
        for joint, values in zip(totals, row[1:6], strict=True):
            joint.extend(values)
    samples, performance, paths, control, missing = totals
    assert len(performance) + len(missing) == 6 * len(SPLIT[tier]) * 6 and len(control) == 1
    folder = HOME / f"{tier}-{y}-{o}"
    folder.mkdir(parents=True, exist_ok=True)
    names = {}
    for stem, cols, content in [
        ("plans", "年 递补 费用 启动 时间 行情截止 原多 原空 新多 新空 共同多 共同空", samples),
        (
            "weights",
            PREFIX + " 版本 方案 复用 " + STATS + " 平均净敞口绝对值 总成交额 小时标准差 资金上限",
            performance,
        ),
        ("controls", PREFIX + " 版本 最大逐时差 最大指标差", control),
        ("missing", PREFIX + " 版本 原因", missing),
    ]:
        output = folder / (stem + ".csv")
        fields = cols.split()
        assert all(len(r) == len(fields) for r in content), (stem, len(fields))
        write_csv(output, fields, content)
        names[output.name] = digest(output)
    arrays = folder / "income.npz"
    if not arrays.exists():
        np.savez_compressed(arrays, net=np.stack(paths))
    else:
        with np.load(arrays, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(paths), rtol=0, atol=1.0e-7)
    names[arrays.name] = digest(arrays)
    previous = MATCH["receipts"][folder.name]
    frozen(
        folder / "validated.json",
        dict(
            proof=KEY,
            previous=previous,
            code=digest(Path(__file__)),
            files=names,
            paths=len(paths),
            missing=len(missing),
        ),
    )
    return len(paths), len(missing)


def main(n, stage):
    assert stage in ("test", "all") and 1 <= n <= 17
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["sources"].items())
    if stage == "test":
        for job in [(2022, 0, "pressure", 0, 1), (2026, 1, "regular", 0, 1)]:
            result = run(job)
            print(job, len(result[1]), len(result[2]), len(result[4]), len(result[5]), result[-1], flush=True)
        return
    work = [
        (y, o, tier, i, i + width)
        for tier in SPLIT
        for width in (6 // len(SPLIT[tier]),)
        for i in range(0, 6, width)
        for y, o in [*CASES, (2022, 0)]
    ]
    assert len(work) == 30
    pending = {}
    log = []
    receipts = {}
    count = loss = 0
    start = time.time_ns() // 1000000
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        queue = {pool.submit(run, job): job for job in work}
        for future in as_completed(queue):
            result = future.result()
            job = queue.pop(future)
            assert result[0] == job
            key = job[:3]
            pending.setdefault(key, []).append(result)
            duration = result[-1]
            log.append([*job, len(result[2]), len(result[5]), duration])
            if len(pending[key]) == len(SPLIT[key[2]]):
                complete, errors = save(pending.pop(key), key)
                count += complete
                loss += errors
                folder = f"{key[2]}-{key[0]}-{key[1]}"
                receipts[folder] = digest(HOME / f"{folder}/validated.json")
            print("已完成", len(log), len(work), job, round(duration, 3), count, loss, flush=True)
    assert count + loss == 1080 and len(receipts) == 12 and not pending
    end = time.time_ns() // 1000000
    record = HOME / "timing.csv"
    write_csv(record, "年 递补 费用 起点起 起点止 路径 未完成 计算秒数".split(), log)
    frozen(
        HOME / "evidence.json",
        dict(
            plan=KEY,
            issued_ms=read(PLAN)["issued_ms"],
            begin=start,
            end=end,
            elapsed=(end - start) / 1000,
            workers=n,
            received=receipts,
            profiles=count,
            failed=loss,
            files=digest(record),
            cached=360,
            checked=12,
        ),
    )
    print(count, loss, n, (end - start) / 1000)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
