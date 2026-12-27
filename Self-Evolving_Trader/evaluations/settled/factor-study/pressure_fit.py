from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from pressure_audit import HOME, CASES
from pressure_flow_gate import CACHED, signal

DIR = HOME / "predictions-39"
KEY = "05accc540b8a5dd193d821ebd3674a1297a371f1224489bcecee1077ea8a9fbd"
PLAN = HOME / "predictions-39.json"
CTX = HOME / "attribution-03"
MICRO = HOME / "intrahour-25/features"
BLOCKS = (6, 24, 72)
TOTAL = {}


def verified_data(root, metadata, key):
    f = root / key
    assert digest(f) == read(root / metadata)["files"][key]
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def inputs(key):
    signal(key)
    data, weights, _ = CACHED.pop(key)
    book = verified_data(CTX, "summary.json", f"context-{key[0]}-{key[1]}.npz")
    micro = verified_data(MICRO, "evidence.json", f"{key[0]}-{key[1]}.npz")
    assert np.array_equal(data.clock, book["clock"]) and np.array_equal(data.clock, micro["clock"])
    w = weights[41]
    flow = book["state"]
    intraday = micro["features"]
    records = []
    for month, (a, b) in enumerate(data.spans):
        amount = w[a:b]
        last = np.vstack([np.zeros_like(amount[:6]), amount[:-6]])
        first = (np.abs(amount) > 1.0e-8) & (last * amount <= 0)
        t, j = np.nonzero(first)
        idx = a + t
        direction = np.sign(w[idx, j])
        stats = flow[idx, j].copy()
        stats[:, 12] *= 1000.0
        stats[:, 10] *= 100.0
        stats[:, 11] *= 100.0
        stats[:, 13] -= 1.0
        stats[:, 15] -= 0.5
        market = data.inputs[idx]
        valid = np.isfinite(stats)
        adjusted = np.nan_to_num(stats, nan=0.0)
        volume = intraday[:, idx, j].T
        score = np.column_stack(
            (
                direction,
                np.abs(w[idx, j]),
                np.sign(w[idx].sum(1)),
                w[idx].sum(1),
                np.abs(w[idx]).sum(1),
                np.clip(adjusted, -3.0, 3.0),
                np.abs(adjusted[:, :5]),
                np.where(valid[:, [5, 9]], 0.0, 1.0),
                np.nan_to_num(market[:, :28]),
                volume,
            )
        )
        x = np.column_stack((score, score[:, 4:] * direction[:, None]))
        assert np.isfinite(x).all()
        payment = np.cumsum(data.hour[a:b, :, 2], axis=0)
        opening = data.hour[idx, :, 0]
        returns = {}
        for hours in BLOCKS:
            end = t + hours - 1
            good = end < len(amount)
            clipped = np.minimum(end, len(amount) - 1)
            gains = (data.hour[a + clipped, :, 1] - opening - (payment[clipped] - payment[t])) / opening
            price = gains[np.arange(len(j)), j]
            absolute = np.clip(direction * price, -0.15, 0.15) - 0.002
            adjusted_gains = np.clip(direction * (price - gains.mean(1)), -0.15, 0.15) - 0.002
            returns[hours] = np.where(good[:, None], np.column_stack((absolute, adjusted_gains)), np.nan)
        records.append((int(data.clock[a]), idx, j, x, data.clock[idx], returns))
    return data.clock, records


def solve(values, labels, frame):
    mean = values.mean(0)
    sd = np.maximum(1.0e-5, values.std(0))
    z = np.clip((values - mean) / sd, -4.0, 4.0)
    x = np.clip((frame - mean) / sd, -4.0, 4.0)
    prior = labels.mean(0)
    size = len(labels)
    ridge = 0.10 * size
    coeff = np.linalg.solve(z.T @ z + ridge * np.eye(z.shape[1]), z.T @ (labels - prior))
    return prior + x @ coeff, float(np.abs(coeff).max())


def train(cohort):
    y, o = cohort
    clock, months = TOTAL[cohort]
    windows = [120, 365, 0]
    projected = np.zeros((3, 3, 2, len(clock), 20))
    samples = []
    active = np.zeros((len(clock), 20), dtype=bool)
    archive = []
    for year in range(2023, y):
        archive.extend(TOTAL[year, 0][1])
    for first, idx, col, frame, moment, current in months:
        active[idx, col] = True
        cutoff = first - 86400
        if y == 2023:
            archive.append((first, idx, col, frame, moment, current))
            continue
        history = np.vstack([r[3] for r in archive])
        times = np.concatenate([r[4] for r in archive])
        assert max(times) < first and min(moment) >= first
        for c, h in enumerate(BLOCKS):
            truth = np.vstack([r[-1][h] for r in archive])
            mature = (times + h * 3600 <= cutoff) & np.isfinite(truth).all(axis=1)
            for r, days in enumerate(windows):
                keep = mature if days == 0 else mature & (times >= first - days * 86400)
                count = int(keep.sum())
                if count < 500:
                    samples.append([y, o, utc(first)[:7], first, cutoff, h, days, count, 0, 0, 0, 0])
                    continue
                last = int((times[keep] + h * 3600).max())
                assert last <= cutoff and last < first
                result, coef = solve(history[keep], truth[keep], frame)
                assert np.isfinite(result).all()
                projected[c, r, 0, idx, col] = result[:, 0]
                projected[c, r, 1, idx, col] = result[:, 1]
                samples.append(
                    [
                        y,
                        o,
                        utc(first)[:7],
                        first,
                        cutoff,
                        h,
                        days,
                        count,
                        last,
                        len(result),
                        int((result[:, 0] < 0).sum()),
                        coef,
                    ]
                )
        archive.append((first, idx, col, frame, moment, current))
    output = DIR / "estimates" / f"{y}-{o}.npz"
    np.savez_compressed(output, scores=projected, clock=clock, active=active)
    return output.name, digest(output), samples


def main(n):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    start = time.time()
    destination = DIR / "estimates"
    destination.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        for item, result in zip(CASES, pool.map(inputs, CASES), strict=True):
            TOTAL[item] = result
            print(item, sum(len(x[1]) for x in result[1]), flush=True)
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=min(n, 5), mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(train, task) for task in CASES]):
            name, proof, training = future.result()
            rows.extend(training)
            files[name] = proof
    f = destination / "audit.csv"
    write_csv(
        f,
        "年 递补 月份 月初 标签截止 期限 窗口天 样本数 最晚到期 预测数 预计不利次数 最大绝对参数".split(),
        sorted(rows),
    )
    files[f.name] = digest(f)
    frozen(
        destination / "locked.json",
        dict(plan=KEY, source=digest(Path(__file__)), files=files, seconds=time.time() - start),
    )
    print(len(rows), min(q[7] for q in rows), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
