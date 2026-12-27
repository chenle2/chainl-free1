from pathlib import Path
import sys
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc, timestamp
from sim.rate_fit import month_edges
from family_review import validated, CASES, SOURCE
from family_review import ROOT

HOME = ROOT / "strategy-routing"
RULE = "ece93e321882fc5d46303379232c6e2dbfb2111a5f14ca8d277026b2bb7568e7"
FEATURES = read(HOME / "2023-0.json")
COLUMNS = tuple(FEATURES["columns"])
GROUPS = tuple(FEATURES["strategies"])


def check():
    plan = ROOT / "strategy-routing.json"
    assert digest(plan) == RULE and tuple(read(plan)["roster"]) == GROUPS
    assert FEATURES["code"] == digest(SOURCE / "route_features.py")
    assert all(digest(ROOT / k) == v for k, v in read(plan)["sources"].items())
    assert SIZES == (14, 28, 47)


VERSIONS = (
    "原方案",
    "全部因素半仓切换",
    "全部因素完全切换",
    "只允许减仓",
    "只转向持仓差异",
    "仅使用价格",
    "价格成交与持仓",
    "固定一半持仓差异",
)
SIZES = (COLUMNS.index("active6"), COLUMNS.index("base_net"), len(COLUMNS))
STORE = HOME / "models"


def series(year, omit):
    stem = f"{year}-{omit}"
    p = HOME / (stem + ".json")
    info = read(p)
    infile = p.with_suffix(".npz")
    assert (
        info["rule"] == RULE
        and info["code"] == digest(SOURCE / "route_features.py")
        and tuple(info["columns"]) == COLUMNS
        and digest(infile) == info["sha"]
    )
    with np.load(infile, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    dates = data["clock"]
    assert np.array_equal(dates, np.arange(info["begin"], info["end"], 3600))
    gains = np.zeros((6, len(dates), len(GROUPS)))
    proof = {}
    raw = {kind: validated(year, omit, kind) for kind in ("regular", "direct")}
    for j, name in enumerate(GROUPS[:4]):
        k = "direct" if j == 1 else "regular"
        a, _, paths, failed, identity = raw[k]
        assert not len(failed)
        proof[k] = identity
        for phase in range(6):
            ids = a[(a.策略 == name) & (a.复投 == 0) & (a.启动 == phase) & (a.费用 == "regular")]
            assert sorted(ids.延迟秒) == [0, 60, 180]
            gains[phase, :, j] = paths[ids.index].mean(0)
    outcomes = np.full((len(dates), len(GROUPS)), np.nan)
    same = np.zeros(len(dates), bool)
    for begin, stop in month_edges(info["begin"], info["end"]):
        month = (dates >= begin) & (dates < stop)
        for phase in range(6):
            idx = np.flatnonzero(month & (dates + 21600 <= stop) & (dates // 3600 % 6 == phase))
            outcomes[idx] = np.stack([gains[phase, idx + i] for i in range(6)]).sum(0)
            same[idx] = True
    assert same.sum() == len(dates) - 60 and np.isfinite(outcomes[same]).all()
    assert np.isnan(outcomes[~same]).all() and (outcomes[same, -1] == 0.0).all()
    return dict(
        **data, signal=outcomes - outcomes[:, :1], whole=same, proof=dict(sources=proof, inputs=digest(p))
    )


def scaled(features, past, origin, scale):
    values = np.where(np.isfinite(features), features, past)
    return np.clip((values - origin) / scale, -3.0, 3.0)


def fit(x, y, clock, cutoff):
    assert len(x) == len(y) == len(clock) and len(x) > 1000
    assert clock.max() + 21600 <= cutoff - 86400 and np.isfinite(y).all()
    mass = np.exp2((clock - cutoff) / (365 * 86400.0))
    mass /= mass.sum()
    base = np.nanmedian(x, axis=0)
    values = np.where(np.isfinite(x), x, base)
    center = mass @ values
    scale = np.maximum(np.sqrt(mass @ ((values - center) ** 2)), 1.0e-8)
    data = scaled(x, base, center, scale)
    clipped = np.clip(y, *np.quantile(y, [0.01, 0.99], axis=0))
    u = mass @ data
    v = mass @ clipped
    a = data - u
    b = clipped - v
    beta = np.linalg.solve((a.T * mass) @ a + 0.1 * np.eye(a.shape[1]), (a.T * mass) @ b)
    offset = v - u @ beta
    assert np.isfinite(beta).all() and np.isfinite(offset).all()
    return base, center, scale, beta, offset


def forecast(features, model):
    base, center, scale, beta, offset = model
    return scaled(features, base, center, scale) @ beta + offset


def choose(raw, forecasts, eligible):
    assert raw.shape[1:] == (5, 20) and forecasts.shape[1:] == (3, 5)
    burden = 9.8 * abs(raw - raw[:, :1]).sum(2)
    assert (burden[:, 0] == 0).all() and (forecasts[:, :, 0] == 0).all()
    rules = [
        (2, [0]),
        (2, range(5)),
        (2, range(5)),
        (2, [0, 4]),
        (2, [0, 1]),
        (0, range(5)),
        (1, range(5)),
        (2, [0, 1]),
    ]
    result = np.zeros((len(raw), len(rules)), np.int8)
    margins = np.zeros_like(result, dtype=float)
    offsets = np.arange(len(raw))
    for k, (idx, options) in enumerate(rules):
        diff = forecasts[:, idx] - burden
        valid = eligible & np.isin(np.arange(5), list(options))
        best = np.argmax(np.where(valid, diff, -np.inf), axis=1)
        if k == 7:
            best = eligible[:, 1].astype(int)
        result[:, k] = best
        margins[:, k] = diff[offsets, best]
    assert np.all(margins[:, :-1] >= 0) and np.all(result[:, 0] == 0)
    return result, margins


def weights(targets, actions, version):
    assert 0 <= version < len(VERSIONS)
    if version == 0:
        return targets[:, 0]
    fraction = 1.0 if version == 2 else 0.5
    alt = targets[np.arange(len(actions)), actions[:, version]]
    mixed = targets[:, 0] + fraction * (alt - targets[:, 0])
    assert np.isfinite(mixed).all() and abs(mixed).sum(1).max() <= 1.000001 and abs(mixed).max() < 0.250001
    return mixed


def compute(history, key):
    year, omit = key
    current = history[key]
    since = timestamp(f"{year}-01-01")
    dates = current["clock"]
    assert dates[0] == since
    keys = [(y, 0) for y in range(2023, year)] + [key]

    def joined(label):
        return np.concatenate([history[i][label] for i in keys])

    times, labels, features, complete = map(joined, ("clock", "signal", "inputs", "whole"))
    assert np.all(np.diff(times) == 3600)
    scores = np.full((len(dates), len(SIZES), len(GROUPS)), np.nan)
    receipts = []
    fitted = {}
    for left, right in month_edges(since, int(dates[-1] + 3600)):
        window = (dates >= left) & (dates < right)
        known = (times + 21600 <= left - 86400) & complete
        for phase in range(6):
            train = known & (times // 3600 % 6 == phase)
            target = window & (dates // 3600 % 6 == phase)
            assert train.any() and target.any()
            for j, width in enumerate(SIZES):
                model = fit(features[train, :width], labels[train], times[train], left)
                scores[target, j] = forecast(current["inputs"][target, :width], model)
                if j == 2:
                    fitted[f"{left}-{phase}"] = [a.tolist() for a in model]
            receipts.append(
                [
                    utc(left),
                    phase,
                    int(train.sum()),
                    int(times[train][-1] + 21600),
                    int(dates[target][0]),
                    int(dates[target][-1]),
                ]
            )
    assert np.isfinite(scores).all() and all(when - end >= 86400 for _, _, _, end, when, _ in receipts)
    actions, edge = choose(current["targets"], scores, current["seen"])
    return dict(actions=actions, scores=scores, margin=edge), receipts, fitted


def execute(mode):
    check()
    active = {k: series(*k) for k in CASES}
    STORE.mkdir(exist_ok=True)
    for key in CASES[1:]:
        y, o = key
        data, receipts, fitted = compute(active, key)
        prefix = f"{y}-{o}"
        dst = STORE / (prefix + ".npz")
        proofs = {
            f"{year}-{omit}": v["proof"]
            for (year, omit), v in active.items()
            if year < y or (year, omit) == key
        }
        meta = STORE / (prefix + ".json")
        fits = STORE / (prefix + "-fit.json")
        if mode == "record":
            np.savez_compressed(dst, **data)
            frozen(fits, fitted)
            frozen(
                meta,
                dict(
                    rule=RULE,
                    code=digest(Path(__file__)),
                    receipts=receipts,
                    sources=proofs,
                    values=digest(dst),
                    fits=digest(fits),
                ),
            )
        elif mode == "verify":
            prior = read(meta)
            assert (
                prior["sources"] == proofs
                and prior["receipts"] == receipts
                and prior["rule"] == RULE
                and prior["code"] == digest(Path(__file__))
            )
            assert prior["values"] == digest(dst) and prior["fits"] == digest(fits)
            with np.load(dst, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["actions"], data["actions"])
                for k in ("scores", "margin"):
                    np.testing.assert_allclose(f[k], data[k], atol=1.0e-7, rtol=1.0e-10)
            registered = read(fits)
            assert set(registered) == set(fitted)
            for name, model in fitted.items():
                for a, b in zip(model, registered[name], strict=True):
                    np.testing.assert_allclose(a, b, atol=1.0e-7, rtol=1.0e-10)
        else:
            raise ValueError("无效模式")
        print(
            prefix,
            len(receipts),
            np.bincount(data["actions"][:, 1], minlength=5).tolist(),
            digest(dst)[:10],
            flush=True,
        )


if __name__ == "__main__":
    execute(sys.argv[1])
