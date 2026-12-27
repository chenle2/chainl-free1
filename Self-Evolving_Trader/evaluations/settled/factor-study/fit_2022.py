from __future__ import annotations
from collections import deque
from pathlib import Path
import sys
import numpy as np
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_fit import month_edges, sample
from sim.rate_learning import training, fit_ridge
from sim.ridge_signal import columns
from sim.direction_model import train
from sim.rate_audit import write_csv

CACHE = Path("evaluations/winter-ml")
OUT = Path("evaluations/settled/factor-study/iteration/minute-fills")
TARGET = OUT / "stress-2022"
FORWARD = Path("evaluations/live/forward")
PRIOR = Path("evaluations/full/liquid-2021")
OLD = Path("evaluations/full/liquid-2022")
FIXED = TARGET / "corrected"
FIRST = timestamp("2021-01-01")
BEGIN = timestamp("2022-01-01")
END = timestamp("2023-01-01")
RULE = "d3c2d99c9403d9cf6134f01c464f0446128ce358d9b69db72e3ba3d62cd6aac2"


def roots(kind):
    assert kind in ("original", "corrected")
    return {2021: PRIOR, 2022: OLD if kind == "original" else FIXED}


def risk(view, features, first, queue, parameters):
    start = first - 3
    anchor = int(view.panel.time[start])
    last = max(q.end for q in queue)
    assert last <= anchor and anchor + 10800 == view.panel.time[first]
    mean, scale, reg, _, _ = fit_ridge(queue, anchor, parameters["penalty"])
    grid = np.zeros(features.shape[:2], dtype=np.float64)
    x = features[start:].reshape((-1, features.shape[-1]))
    grid[start:] = reg.predict(np.clip((x - mean) / scale, -6.0, 6.0))[:, 0].reshape(grid[start:].shape)
    assert np.isfinite(grid).all()
    return grid, last


def write_data(file, values):
    if file.exists():
        with np.load(file, allow_pickle=False) as db:
            assert set(db.files) == set(values)
            for key, val in values.items():
                if np.asarray(val).dtype.kind == "f":
                    np.testing.assert_allclose(db[key], val, atol=1.0e-9, rtol=1.0e-8)
                else:
                    assert np.array_equal(db[key], val)
        return
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(file)


def run(kind):
    assert digest(OUT / "stress-2022.json") == RULE
    table = roots(kind)
    evidence = {}
    paths = [CACHE / "learning.json", FORWARD / "trial.json", FORWARD / "base-relative/model.json"]
    params = read(paths[0])
    assert (
        params["history"] == 12
        and params["embargo"] == 24
        and params["lag"] == 1
        and params["sample_step"] == 6
        and 48 in params["horizons"]
    )
    assert timestamp(params["start"]) == FIRST and timestamp(params["end"]) == END
    assert digest(paths[2]) == read(paths[1])["versions"]["base-relative"]
    config = read(paths[2])["direction"]["config"]
    assert (
        config["history"] == 12 and config["embargo"] == 24 and config["lag"] == 1 and config["horizon"] == 6
    )
    for folder in table.values():
        paths.extend(folder / name for name in ("panel.npz", "pool.json", "bars.json"))
    trained = train(table, FIRST, END, config)
    directory = TARGET / f"fits-{kind}"
    directory.mkdir(parents=True, exist_ok=True)
    proof = directory / "directions.json"
    frozen(proof, trained)
    evidence[proof.name] = digest(proof)
    seen = deque(maxlen=params["history"])
    summary = []
    for a, b in month_edges(FIRST, END):
        key = utc(a)[:7]
        folder = table[int(key[:4])]
        view, n = sample(folder, "20", a, b)
        p = view.panel
        cohort = next(z for z in read(folder / "pool.json")["cohorts"] if timestamp(z["asof"]) == a)
        assert (
            set(cohort["symbols"][:20]) == set(p.symbols)
            and len(p.symbols) == 20
            and timestamp(cohort["source_end"]) < a
        )
        assert n == 960 and np.array_equal(p.time, np.arange(a - 40 * 86400, b, 3600))
        names, x = columns(p)
        if a >= BEGIN:
            assert len(seen) == 12
            forecast, last = risk(view, x, n, seen, params)
            base = CACHE / (key + "-48.npz")
            paths.append(base)
            with np.load(base, allow_pickle=False) as raw:
                assert list(raw["symbols"]) == list(p.symbols) and list(raw["terms"]) == list(names)
                assert int(raw["prior"]) == last and np.array_equal(raw["time"], p.time)
                delta = abs(raw["risk_ridge"] - forecast)
                if kind == "original":
                    np.testing.assert_allclose(raw["risk_ridge"], forecast, atol=1.0e-8, rtol=1.0e-7)
            fit = trained["months"][key]
            assert timestamp(fit["end"]) <= a - 10800 and fit["symbols"] == list(p.symbols)
            f = directory / (key + ".npz")
            write_data(
                f, dict(prediction=forecast, time=p.time, prior=np.array(last), symbols=np.array(p.symbols))
            )
            evidence[f.name] = digest(f)
            summary.append(
                [
                    key,
                    cohort["source_end"],
                    utc(last),
                    fit["end"],
                    sum(len(z.x) for z in seen),
                    fit["observations"],
                    float(delta.max()),
                    int((delta > 1e-7).sum()),
                ]
            )
        seen.append(training(view, x, n, params["lag"], params["sample_step"], 48, params["embargo"]))
    assert len(summary) == len(trained["months"]) == 12
    f = directory / "dates.csv"
    write_csv(
        f,
        "月份 入池数据截至 选币标签截至 方向标签截至 选币训练数 方向训练数 复算差值上限 变化数".split(),
        summary,
    )
    evidence[f.name] = digest(f)
    frozen(
        directory / "registry.json",
        dict(
            design=RULE,
            kind=kind,
            script=digest(Path(__file__)),
            input={str(p): digest(p) for p in paths},
            tables=evidence,
        ),
    )
    print(kind, len(summary), max(r[6] for r in summary), sum(r[7] for r in summary), summary[0], summary[-1])


if __name__ == "__main__":
    run(sys.argv[1])
