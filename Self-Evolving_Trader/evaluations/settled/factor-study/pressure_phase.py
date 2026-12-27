from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import gc
import sys
import time
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from paired_engine import history, planned, config, run, FIELDS
from family_review import validated, ROOT, CASES
from matched_fills import Shortfall

KEY = "80949ff780b71614bf60b594600f2cdb0818f6b0e05edd7e7d9c90c4c495df96"
BASE = ROOT / "pressure-gain"
PLAN = BASE / "phase-01.json"
LABEL = read(PLAN)["design"]["方案"]
MODEL = "regime-half"
OUT = BASE / "phase-01"
TIER = "pressure"
HEAD = "年 递补 启动 延迟 复投 版本 方法"
CACHE = {}


def smooth(w, n):
    p = np.vstack([np.zeros((1, w.shape[1])), w.cumsum(0)])
    end = np.arange(1, len(p))
    first = np.maximum(0, end - n)
    return (p[end] - p[first]) / (end - first)[:, None]


def distribute(weight, wanted):
    result = np.zeros_like(weight)
    for side in (1, -1):
        aim = np.maximum(side * wanted, 0.0).sum(1)[:, None]
        part = np.where(wanted * side > 0, np.maximum(side * weight, 0.0), 0.0)
        raw = np.maximum(side * wanted, 0.0)
        part = np.where(part.sum(1)[:, None] < 1e-6, raw, part)
        for _ in range(20):
            left = aim
            new = part * (left / np.maximum(1.0e-14, part.sum(1)[:, None]))
            locked = (new >= 0.25) & (part > 0)
            if not locked.any():
                result += new * side
                break
            piece = np.where(locked, 0.25, 0.0)
            result += piece * side
            part[locked] = 0.0
            aim = aim - piece.sum(1)[:, None]
        assert (aim >= -1.0e-8).all()
    np.testing.assert_allclose(np.abs(result).sum(1), np.abs(wanted).sum(1), atol=1e-7, rtol=0.0)
    return result


def arms(w):
    a, b, c = (smooth(w, n) for n in (3, 6, 12))

    def same(z):
        return np.where(w * z > 0, (w + z) * 0.5, w)

    def one(side):
        other = w.copy()
        affected = side * w > 0
        valid = np.where(affected, np.maximum(side * b, 0.0), 0.0)
        cap = np.maximum(side * w, 0.0).sum(1)
        amount = np.maximum(valid.sum(1), 1.0e-8)
        ratio = np.minimum(1.0, cap / amount)
        other[affected] = (w * 0.5 + side * valid * ratio[:, None] * 0.5)[affected]
        return other

    values = [
        w,
        a,
        b,
        c,
        same(b),
        one(1),
        one(-1),
        distribute(0.5 * w + np.where(w * b > 0, 0.5 * b, 0.0), w),
        same(c),
    ]
    for index, x in enumerate(values):
        if index == 0:
            continue
        x[np.abs(x) < 1e-11] = 0.0
        x /= np.maximum(np.abs(x).sum(1), 1.0)[:, None]
        assert np.isfinite(x).all() and np.abs(x).max() <= 0.250001 and np.abs(x).sum(1).max() <= 1.000001
    return np.stack(values)


def prepared(data):
    out = []
    assert data.proposal["seen"][:, 0].all()
    for a, b, v, n, first, end in data.months:
        w = data.proposal["targets"][first:end, 0]
        values = arms(w)
        np.testing.assert_allclose(values[:, :120], arms(w[:120]), atol=1.0e-10, rtol=0.0)
        out.append(values)
    return np.concatenate(out, axis=1)


def sources(year, omit):
    source = history(year, omit, TIER, (MODEL,))
    df, _, net, bad, proof = validated(year, omit, TIER)
    assert bad.empty
    original = {}
    for i, r in df[df.策略 == MODEL].iterrows():
        original[int(r.启动), int(r.延迟秒), int(r.复投)] = (
            net[i].copy(),
            int(r.成交笔数),
            float(r.综合交易成本),
        )
    assert len(original) == 24
    weights = prepared(source)
    assert np.allclose(weights[0], source.proposal["targets"][:, 0], atol=1e-11, rtol=0)
    CACHE[year, omit] = (source, weights, original, proof)


def run_phase(job):
    y, o, phase = job
    source, weights, prior, proof = CACHE[y, o]
    folder = OUT / f"{y}-{o}-{phase}"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "verified.json"
    if stamp.exists():
        data = read(stamp)
        assert (
            data["code"] == digest(Path(__file__))
            and data["plan"] == KEY
            and data["baseline"] == proof
            and data["source"] == source.source
        )
        assert all(digest(folder / f) == v for f, v in data["files"].items())
        return job, data["count"], data["failed"], 0.0
    began = time.perf_counter()
    model = config(MODEL, TIER)
    cash = model["scenario"]["costs"]
    assert cash["commission"] == 7.5 and cash["slippage"] == 2.0 and model["capital"] == 10000
    rows, control, errors, series, coins = [], [], [], [], []
    for k, caption in enumerate(LABEL):
        schedule = planned(source.months, phase, weights[k], source.proposal["seen"][:, 0])
        for lag in (180, 600):
            for flag in (0, 1):
                prefix = [y, o, phase, lag, flag, k, caption]
                try:
                    summary, path, symbols, _ = run(source, schedule, dict(model, reinvest=bool(flag)), lag)
                except Shortfall as error:
                    if k == 0:
                        raise
                    errors.append([*prefix, str(error)])
                    continue
                if k == 0:
                    expected, fills, fee = prior[phase, lag, flag]
                    np.testing.assert_allclose(path, expected, rtol=0, atol=1e-6)
                    assert abs(summary[7] - fee) < 1.0e-6 and int(summary[10]) == fills
                    control.append(
                        [*prefix, float(abs(path - expected).max()), int(summary[10]), summary[7] - fee]
                    )
                rows.append([*prefix, *summary])
                series.append(path)
                coins.extend([*prefix, token, value] for token, value in sorted(symbols.items()))
    assert len(rows) + len(errors) == len(LABEL) * 4 and len(control) == 4
    files = {}
    for stem, cols, items in [
        ("accounts", FIELDS, rows),
        ("controls", "逐时最大误差 成交数 成本差", control),
        ("missing", "原因", errors),
        ("coins", "合约 净收益", coins),
    ]:
        file = folder / (stem + ".csv")
        write_csv(file, (HEAD + " " + cols).split(), items)
        files[file.name] = digest(file)
    saved = folder / "hourly.npz"
    np.savez_compressed(saved, net=np.stack(series))
    files[saved.name] = digest(saved)
    frozen(
        stamp,
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            source=source.source,
            baseline=proof,
            files=files,
            count=len(rows),
            failed=len(errors),
        ),
    )
    source.quotes.cache_clear()
    gc.collect()
    return job, len(rows), len(errors), time.perf_counter() - began


def main(workers):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    start = time.time_ns() // 1000000
    jobs = []
    for year, omit in CASES:
        if year < 2023:
            continue
        sources(year, int(omit))
        jobs.extend((year, int(omit), phase) for phase in range(6))
        print("输入", year, omit, flush=True)
    assert len(jobs) == 30 and 1 <= workers <= 24
    good, loss = 0, 0
    names = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        work = [pool.submit(run_phase, k) for k in jobs]
        for f in as_completed(work):
            (y, o, i), a, b, spent = f.result()
            good += a
            loss += b
            tag = f"{y}-{o}-{i}"
            names[tag] = digest(OUT / tag / "verified.json")
            print("已完成", tag, len(names), a, b, round(spent, 2), flush=True)
    assert good + loss == 1080 and len(names) == 30
    frozen(
        OUT / "receipts.json",
        dict(
            threads=workers,
            plan=KEY,
            script=digest(Path(__file__)),
            start=start,
            finish=time.time_ns() // 1000000,
            valid=good,
            failed=loss,
            receipts=names,
        ),
    )
    print("四年压力", good, loss)


if __name__ == "__main__":
    main(int(sys.argv[1]))
