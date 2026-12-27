from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import csv
import time
import gc
import numpy as np
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_inputs import load_data, BASE, CASES
from pressure_engine import run_year, FailedFill
from pressure_phase import HEAD, FIELDS, OUT as PRIOR
from pressure_audit import HOME

STATE = {}
SETTINGS = {}


def parent(y, o, p):
    folder = PRIOR / f"{y}-{o}-{p}"
    manifest = folder / "verified.json"
    records = read(manifest)
    assert digest(manifest) == read(PRIOR / "receipts.json")["receipts"][folder.name]
    assert all(digest(folder / k) == v for k, v in records["files"].items())
    with np.load(folder / "hourly.npz", allow_pickle=False) as data:
        value = data["net"]
    with (folder / "accounts.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {
        (int(r["延迟"]), int(r["复投"]), int(r["版本"])): (
            value[i],
            np.array([float(r[g]) for g in FIELDS.split()]),
        )
        for i, r in enumerate(rows)
    }


def run(job):
    y, o, phase = job
    src, weights = STATE[y, o]
    spec = SETTINGS
    folder = spec["folder"] / f"{y}-{o}-{phase}"
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "verified.json"
    if receipt.exists():
        ref = read(receipt)
        assert all(ref[k] == v for k, v in spec["proof"].items())
        assert all(digest(folder / k) == v for k, v in ref["files"].items())
        return job, ref["count"], ref["failed"], 0.0
    start = time.perf_counter()
    approved = parent(y, o, phase)
    scheduled = np.arange(len(src.clock)) % 6 == phase
    rows, failures, matched, gains, coins, changes = [], [], [], [], [], []
    for idx, label in enumerate(spec["labels"]):
        w = weights[idx]
        old = src.targets[:, 0]
        if spec["block"] is not None:
            w, on, options = spec["block"](src, phase, idx, w, scheduled)
        else:
            on = scheduled
            options = {}
        change = abs(w - old).sum(1)
        changes.append(
            [
                y,
                o,
                phase,
                idx,
                label,
                int(on.sum()),
                int((on & (change > 1.0e-8)).sum()),
                float(change[on].sum()),
                float((np.maximum(w, 0.0) - np.maximum(old, 0.0))[on].sum()),
                float((np.maximum(-w, 0.0) - np.maximum(-old, 0.0))[on].sum()),
            ]
        )
        for lag in (180, 600):
            for flag in (0, 1):
                prefix = [y, o, phase, lag, flag, idx, label]
                settings = [
                    10000.0,
                    options.get("capital", 10000.0),
                    flag,
                    7.5,
                    2.0,
                    4.0,
                    0.05,
                    options.get("threshold", 0.005),
                ]
                try:
                    metrics, net, assets, _ = run_year(src, w, on, lag, settings, False)
                except FailedFill as exc:
                    if idx in spec["controls"]:
                        raise
                    failures.append([*prefix, str(exc)])
                    continue
                if idx in spec["controls"]:
                    original, scores = approved[lag, flag, spec["controls"][idx]]
                    np.testing.assert_allclose(net, original, rtol=0, atol=1e-6)
                    np.testing.assert_allclose(metrics, scores, rtol=0, atol=1e-5)
                    if idx == 0:
                        matched.append(
                            [
                                *prefix,
                                float(abs(net - original).max()),
                                int(metrics[10]),
                                metrics[7] - scores[7],
                            ]
                        )
                rows.append([*prefix, *metrics])
                gains.append(net)
                coins.extend([*prefix, ticker, value] for ticker, value in sorted(assets.items()))
    assert len(matched) == 4 and len(rows) + len(failures) == 4 * len(spec["labels"])
    fields = {}
    for stem, cols, items in [
        ("accounts", HEAD + " " + FIELDS, rows),
        ("controls", HEAD + " 逐时最大误差 成交数 成本差", matched),
        ("missing", HEAD + " 原因", failures),
        ("coins", HEAD + " 合约 净收益", coins),
        ("decisions", "年 递补 启动 版本 方法 调仓期 数量更改 次数加权差异 多头净差 空头净差", changes),
    ]:
        f = folder / (stem + ".csv")
        write_csv(f, cols.split(), items)
        fields[f.name] = digest(f)
    f = folder / "hourly.npz"
    np.savez_compressed(f, net=np.stack(gains))
    fields[f.name] = digest(f)
    frozen(receipt, dict(**spec["proof"], files=fields, count=len(rows), failed=len(failures)))
    return job, len(rows), len(failures), time.perf_counter() - start


def verify_proposals(weights, reference, count):
    assert weights.shape == (count, *reference.shape) and np.isfinite(weights).all()
    assert np.abs(weights).max() <= 0.250001 and np.abs(weights).sum(2).max() <= 1.000001
    np.testing.assert_allclose(weights[0], reference, rtol=0, atol=1.0e-10)


def experiment(tag, program, key, propose, block, controls, workers):
    plan = HOME / f"{tag}.json"
    assert digest(plan) == key and 0 in controls
    meta = read(plan)
    assert all(digest(Path(k)) == v for k, v in meta["inputs"].items())
    kernel = read(HOME / "kernel/62053e9d3399/verified.json")
    assert digest(BASE / "verified.json") == kernel["inputs"]
    assert digest(Path(__file__).with_name("pressure_engine.py")) == kernel["engine"]
    assert digest(PRIOR / "receipts.json") == kernel["baseline"]
    assert 1 <= workers <= 30
    folder = HOME / tag
    destination = folder / "receipts.json"
    assert not destination.exists()
    begin = time.time_ns() // 1000000
    labels = meta["design"]["方案"]
    proof = dict(
        plan=key,
        code=digest(Path(program)),
        grid=digest(Path(__file__)),
        inputs=kernel["inputs"],
        engine=kernel["engine"],
        baseline=kernel["baseline"],
    )
    SETTINGS.update(folder=folder, labels=labels, controls=controls, block=block, proof=proof)
    jobs = []
    for y, o in CASES:
        src = load_data(y, o, True)
        matrix = np.ascontiguousarray(propose(src), dtype=np.float64)
        verify_proposals(matrix, src.targets[:, 0], len(labels))
        STATE[y, o] = (src, matrix)
        jobs.extend((y, o, p) for p in range(6))
    src, w = STATE[2023, 0]
    run_year(
        src,
        w[0],
        np.arange(len(src.clock)) % 6 == 0,
        180,
        [10000.0, 10000.0, 0, 7.5, 2.0, 4.0, 0.05, 0.005],
        False,
    )
    gc.collect()
    launch = time.time_ns() // 1000000
    records = {}
    passed = 0
    missing = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(run, j) for j in jobs]):
            (y, o, p), good, failed, duration = future.result()
            label = f"{y}-{o}-{p}"
            passed += good
            missing += failed
            records[label] = digest(folder / label / "verified.json")
            print(label, len(records), good, failed, round(duration, 3), flush=True)
    assert len(records) == 30 and passed + missing == 120 * len(labels)
    end = time.time_ns() // 1000000
    frozen(
        destination,
        dict(
            **proof,
            script=proof["code"],
            start=begin,
            launch=launch,
            finish=end,
            workers=workers,
            receipts=records,
            valid=passed,
            failed=missing,
        ),
    )
    print("完成", tag, passed, missing, "秒", (end - begin) / 1000)
