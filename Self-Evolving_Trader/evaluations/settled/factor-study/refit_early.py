from __future__ import annotations
from collections import deque
from pathlib import Path
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.direction_model import train
from sim.rate_fit import sample, month_edges
from sim.rate_learning import training, fit_ridge
from sim.ridge_signal import columns
from sim.rate_audit import write_csv
from reviewed_prices import DIRECTORY, OUT, POOLS, save
from repair_conditions import evidence, repaired
from without_lab import BASE, TRAIN, SOURCES, ALL
from assemble import ROOT
from iteration_study import CACHE

from tape_correction import selected, HOME as RESERVE

HOME = RESERVE / "predictions"
END = timestamp("2026-12-25")


def prediction(market, cfg, queue, first, features):
    start = first - 3
    frame = market.panel
    point = int(frame.time[start])
    assert (point + 3 * 3600) == int(frame.time[first])
    mean, scale, reg, _, _ = fit_ridge(queue, point, cfg["penalty"])
    rows = features[start:].reshape(-1, features.shape[-1])
    fitted = reg.predict(np.clip((rows - mean) / scale, -6, 6))[:, 0]
    grid = np.zeros(features.shape[:2])
    grid[start:] = fitted.reshape(grid[start:].shape)
    assert np.isfinite(grid).all()
    return grid


def verify(original, record):
    for name in ("symbols", "terms", "observations", "end"):
        assert original[name] == record[name]
    maximum = 0.0
    for name in ("mean", "scale", "beta", "bias"):
        x, y = np.asarray(original[name]), np.asarray(record[name])
        np.testing.assert_allclose(x, y, rtol=1.0e-7, atol=1.0e-8)
        maximum = max(maximum, float(abs(x - y).max()))
    return maximum


def compute(omit):
    original = SOURCES if omit else POOLS
    assert not omit
    fixed = selected()
    store = BASE if omit else ROOT
    start = timestamp("2022-01-01")
    path = TRAIN if omit else CACHE[2024]
    cfg = read(path / "learning.json")
    assert cfg["history"] == 12 and cfg["lag"] == 1 and cfg["embargo"] == 24 and 48 in cfg["horizons"]
    models = [read(store / "models" / name / "model.json") for name in ALL]
    data = models[0]["direction"]["config"]
    assert all(
        m["direction"]["config"] == data and m["spec"]["members"][0]["base"] == "ridge" for m in models
    )
    earlier = train(original, start, END, data)
    later = train(fixed, start, END, data)
    assert earlier["months"].keys() == later["months"].keys()
    recent = [deque(maxlen=cfg["history"]) for _ in range(2)]
    files = {}
    rows = []
    for a, b in month_edges(start, END):
        tag = utc(a)[:7]
        yr = int(tag[:4])
        output = []
        for j, root in enumerate((original, fixed)):
            view, first = sample(root[yr], "20", a, b)
            p = view.panel
            names, x = columns(p)
            prior = recent[j]
            if len(prior) == prior.maxlen:
                pred = prediction(view, cfg, prior, first, x)
                output.append([pred, max(q.end for q in prior)])
            prior.append(training(view, x, first, cfg["lag"], cfg["sample_step"], 48, cfg["embargo"]))
        if not output:
            continue
        (old, before), (new, after) = output
        assert tag in later["months"] and before == after and after <= a - 3600 * 3
        orig = earlier["months"][tag]
        target = later["months"][tag]
        terr = max(verify(m["direction"]["months"][tag], orig) for m in models)
        with np.load(CACHE[yr] / f"{tag}-48.npz", allow_pickle=False) as raw:
            assert list(raw["symbols"]) == list(p.symbols) and list(raw["terms"]) == list(names)
            assert np.array_equal(raw["time"], p.time) and int(raw["prior"]) == before
            error = float(abs(raw["risk_ridge"] - old).max())
            np.testing.assert_allclose(raw["risk_ridge"], old, atol=1.0e-8, rtol=1.0e-7)
        file = HOME / f"{int(omit)}-{tag}.npz"
        save(dict(prediction=new, time=p.time, prior=np.array(after), symbols=np.array(p.symbols)), file)
        files[file.name] = digest(file)
        diff = abs(old - new)
        rows.append(
            [
                int(omit),
                tag,
                utc(before),
                orig["end"],
                terr,
                error,
                float(diff.max()),
                int((diff > 1.0e-7).sum()),
                float(abs(np.array(orig["beta"]) - target["beta"]).max()),
            ]
        )
    key = HOME / f"direction-{int(omit)}.json"
    frozen(key, later)
    files[key.name] = digest(key)
    print("已复算", omit, len(rows), max(row[5] for row in rows), max(row[6] for row in rows), flush=True)
    return rows, files


def main():
    auth = evidence()
    new = read(OUT / "fixed-2023.json")
    assert new["checks"] == 175200
    HOME.mkdir(exist_ok=True)
    rows, files = compute(False)
    assert len(rows) == 48 and len(files) == 49
    f = OUT / "refit-2023.csv"
    write_csv(
        f,
        [
            "排除LAB",
            "月",
            "相对收益标签截至",
            "方向标签截至",
            "原方向最大误差",
            "原岭回归最大误差",
            "重算后预测最大变化",
            "预测变化格数",
            "方向系数最大变化",
        ],
        rows,
    )
    report = OUT / "upstream-effects.csv"
    corrections = []
    base = DIRECTORY / "forecast"
    directions = read(HOME / "direction-0.json")["months"]
    old = read(base / "direction-0.json")["months"]
    for label in sorted(old):
        path = f"0-{label}.npz"
        with np.load(base / path, allow_pickle=False) as one, np.load(HOME / path, allow_pickle=False) as two:
            diff = abs(one["prediction"] - two["prediction"])
        beta = abs(np.asarray(old[label]["beta"]) - directions[label]["beta"])
        corrections.append([label, float(diff.max()), int((diff > 1.0e-7).sum()), float(beta.max())])
    write_csv(report, ["月", "预测最大差", "超过阈值", "方向系数最大差"], corrections)
    frozen(
        OUT / "refit-2023.json",
        dict(
            market=auth,
            previous=digest(OUT / "fixed-2023.json"),
            files=files,
            report=digest(f),
            controls=digest(report),
        ),
    )
    print(
        max(row[1] for row in corrections),
        max(row[3] for row in corrections),
        sum(row[2] for row in corrections),
    )


if __name__ == "__main__":
    main()
