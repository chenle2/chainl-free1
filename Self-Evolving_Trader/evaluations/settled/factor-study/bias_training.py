from pathlib import Path
import sys
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.rate_fit import month_edges
from sim.regime_observation import digest
from route_training import STORE, series, check, RULE
from family_review import ROOT, SOURCE, CASES

METHOD = "4fa276957e59eefce9aef37d5f0f69e0a67efd2c3d21dc68f1d9b213928879b0"
OUT = ROOT / "forecast-correction"
VERSIONS = (
    "原组合",
    "未修正",
    "仅往返成本",
    "仅校正均值",
    "均值校正及往返成本",
    "校正斜率与截距",
    "近期实际收益",
    "实际收益置信下限",
)


def approved_inputs():
    check()
    p = ROOT / "forecast-correction.json"
    assert digest(p) == METHOD and all(digest(ROOT / k) == v for k, v in read(p)["sources"].items())


def initial(y, o):
    key = f"{y}-{o}"
    d = series(y, o)
    proof = read(STORE / (key + ".json"))
    ref = STORE / (key + ".npz")
    assert digest(ref) == proof["values"] and proof["sources"][key] == d["proof"] and proof["rule"] == RULE
    assert proof["code"] == digest(SOURCE / "route_training.py")
    with np.load(ref, allow_pickle=False) as f:
        chosen = f["actions"][:, 1].astype(int)
        margin = f["margin"][:, 1]
        expected = f["scores"][:, 2]
    rows = np.arange(len(chosen))
    forecast = expected[rows, chosen]
    expense = 9.8 * abs(d["targets"][rows, chosen] - d["targets"][:, 0]).sum(1)
    assert np.max(abs(margin + expense - forecast)) < 1.0e-7
    obs = d["signal"][rows, chosen]
    return dict(
        clock=d["clock"],
        complete=d["whole"],
        picks=chosen,
        raw=forecast,
        fee=expense,
        y=obs,
        source=digest(ref.with_suffix(".json")),
    )


def adjust(stamps, candidates, x, y, until):
    assert stamps[-1] + 21600 <= until - 86400 and np.isfinite(y).all()
    weight = np.exp2((stamps - until) / (180 * 86400.0))
    residual = y - x
    common = weight @ residual / weight.sum()
    common_y = weight @ y / weight.sum()
    output = []
    for group in range(1, 5):
        ids = candidates == group
        assert ids.sum() > 0
        w = weight[ids]
        mass = w.sum()
        alpha = (w @ residual[ids] + 90.0 * common) / (mass + 90.0)
        past = (w @ y[ids] + 90.0 * common_y) / (mass + 90.0)
        a = x[ids]
        b = y[ids]
        center = w @ a / mass
        observed = w @ b / mass
        cov = (w * (a - center)) @ (b - observed)
        variance = (w * (a - center)) @ (a - center)
        slope = np.clip(cov / (variance + 90.0 * (20.0**2)), 0.0, 1.0)
        intercept = past - slope * center
        week = (stamps[ids] - until) // 604800
        _, keys = np.unique(week, return_inverse=True)
        means = np.bincount(keys, weights=w * (b - observed))
        assert len(means) >= 10
        err = np.sqrt(means @ means * len(means) / (len(means) - 1.0)) / mass
        lower = observed - 1.645 * err
        output.append([alpha, intercept, slope, past, lower, observed, err, float(ids.sum()), mass])
    return np.array(output)


def fit(history, key):
    datasets = [v for (year, omit), v in history.items() if year < key[0] or (year, omit) == key]

    def get(k):
        return np.concatenate([v[k] for v in datasets])

    t, whole, chosen, pred, outcome = [get(k) for k in ("clock", "complete", "picks", "raw", "y")]
    assert np.all(np.diff(t) == 3600)
    sample = history[key]
    stamps = sample["clock"]
    options = sample["picks"]
    actions = np.zeros((len(stamps), len(VERSIONS)), dtype=np.int8)
    scores = np.zeros_like(actions, dtype=float)
    records = {}
    for left, right in month_edges(int(stamps[0]), int(stamps[-1]) + 3600):
        past = (t + 21600 + 86400 <= left) & whole & (chosen != 0)
        group = (stamps >= left) & (stamps < right) & (options != 0)
        params = adjust(t[past], chosen[past], pred[past], outcome[past], left)
        a, b, m, mean, lower = params[options[group] - 1, :5].T
        raw = sample["raw"][group]
        fee = sample["fee"][group]
        adjusted = raw + a
        scores[group] = np.column_stack(
            (
                np.zeros(len(raw)),
                raw - fee,
                raw - 2 * fee,
                adjusted - fee,
                adjusted - 2 * fee,
                m * raw + b - 2 * fee,
                mean - 2 * fee,
                lower - 2 * fee,
            )
        )
        actions[group] = np.where(scores[group] > 1.0e-8, options[group, None], 0)
        records[utc(left)] = dict(
            samples=int(past.sum()),
            before=int(t[past][-1] + 21600),
            rows=int(group.sum()),
            coefs=params.tolist(),
        )
    assert (actions[:, 1] == options).all()
    assert ((actions[:, 4] == 0) | (actions[:, 4] == actions[:, 3])).all()
    assert (actions[:, 0] == 0).all() and np.isfinite(scores).all()
    return actions, scores, records


def main(mode):
    approved_inputs()
    history = {k: initial(*k) for k in CASES[1:]}
    OUT.mkdir(exist_ok=True)
    for key in CASES[2:]:
        choices, margin, records = fit(history, key)
        stem = f"{key[0]}-{key[1]}"
        f = OUT / (stem + ".npz")
        meta = f.with_suffix(".json")
        sources = {f"{y}-{o}": v["source"] for (y, o), v in history.items() if y < key[0] or (y, o) == key}
        if mode == "record":
            np.savez_compressed(f, actions=choices, margins=margin)
            frozen(
                meta,
                dict(
                    method=METHOD,
                    source=sources,
                    code=digest(Path(__file__)),
                    values=digest(f),
                    months=records,
                ),
            )
        elif mode == "verify":
            proof = read(meta)
            assert (
                proof["values"] == digest(f)
                and proof["method"] == METHOD
                and proof["source"] == sources
                and proof["code"] == digest(Path(__file__))
            )
            with np.load(f, allow_pickle=False) as saved:
                np.testing.assert_array_equal(choices, saved["actions"])
                np.testing.assert_allclose(margin, saved["margins"], atol=1.0e-7, rtol=0)
            for month, row in records.items():
                old = proof["months"][month]
                np.testing.assert_allclose(row["coefs"], old["coefs"], atol=1.0e-7, rtol=0)
                assert (row["before"], row["samples"], row["rows"]) == (
                    old["before"],
                    old["samples"],
                    old["rows"],
                )
        else:
            raise ValueError("未定义操作")
        print(stem, (choices > 0).sum(0).tolist(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
