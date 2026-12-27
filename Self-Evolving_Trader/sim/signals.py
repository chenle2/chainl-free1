from __future__ import annotations

import numpy as np
import pandas as pd


def changes(x, n):
    r = np.zeros_like(x)
    r[n:] = x[n:] - x[:-n]
    return r


def ema(x, n):
    return pd.DataFrame(x).ewm(span=n, adjust=False).mean().to_numpy()


def volatility(x, n):
    dispersion = ema(x * x, n)
    return np.sqrt(np.maximum(dispersion, 1e-10))


def standardize(x, n):
    return x / volatility(x, n)


def common(x):
    return np.median(x, axis=1, keepdims=True)


def persist(signal, threshold):
    changed = (abs(signal) > threshold) & np.isfinite(signal)
    rows = np.arange(1, len(signal) + 1)[:, None]
    at = np.maximum.accumulate(np.where(changed, rows, 0), axis=0)
    side = np.where(signal > 0, 1, -1)
    return np.where(at > 0, np.take_along_axis(side, np.maximum(0, at - 1), axis=0), 0).astype(np.int8)


def factors(panel):
    lp = np.log(panel.close)
    step = changes(lp, 1)
    vol = volatility(step, 96)
    imbalance = (2 * panel.buy - panel.volume) / np.maximum(panel.volume, 1e-12)
    d = {
        "z": step / vol,
        "flow": imbalance,
        "flow6": ema(imbalance, 6),
        "range": np.log(panel.high / panel.low) / vol,
        "body": (2 * panel.close - panel.high - panel.low) / np.maximum(panel.high - panel.low, 1.0e-12),
        "relative_vol": np.log(vol / volatility(step, 336)),
        "volume": np.log1p(panel.volume / np.maximum(ema(panel.volume, 72), 1.0e-12)),
    }
    for n in (3, 6, 12, 24, 48, 96, 168, 336):
        d[f"m{n}"] = changes(lp, n) / (vol * np.sqrt(n))
    for n in (12, 24, 48, 96, 168, 336):
        d[f"t{n}"] = standardize(ema(lp, n // 4) - ema(lp, n), 336)
        d[f"b{n}"] = standardize(lp - ema(lp, n), 336)
    return {name: np.clip(values, -6, 6) for name, values in d.items()}


def regression_features(features):
    keys = ("z", "flow", "flow6", "body", "relative_vol", "m3", "m12", "m24", "m96", "m336", "t48", "b168")
    own = np.stack([features[k] for k in keys], axis=-1)
    center = np.median(own, axis=1, keepdims=True)
    return np.concatenate([own, np.broadcast_to(center, own.shape)], axis=-1)


def fit(panel, x, horizon, train_end):
    stop = int(panel.time.searchsorted(train_end)) - horizon - 2
    if stop <= 336:
        raise ValueError("拟合时段不够长")
    X = x[336:stop].reshape(-1, x.shape[-1])
    start = 336 + 2
    y = np.log(panel.open[start + horizon : stop + horizon + 2] / panel.open[start : stop + 2]).ravel()
    y = np.clip(y, -0.12, 0.12)
    scale = X.std(axis=0).clip(0.01)
    Z = (X - X.mean(axis=0)) / scale
    regularized = Z.T @ Z + 0.08 * len(y) * np.eye(X.shape[1])
    weights = np.linalg.solve(regularized, Z.T @ (y - y.mean())) / scale
    offset = float(y.mean() - X.mean(axis=0) @ weights)
    predict = X @ weights + offset
    return dict(
        weights=weights.tolist(),
        offset=offset,
        scale=max(1e-7, float(predict.std())),
        horizon=horizon,
        trained_until=train_end,
    )


def underlying(features, spec, x):
    if spec["kind"] == "ridge":
        model = spec["model"]
        return (x @ model["weights"] + model["offset"]) / model["scale"]
    if spec["kind"] == "vote":
        return np.mean([np.sign(features[k]) for k in spec["keys"]], axis=0)
    return features[spec["key"]]


def decide(signal, spec):
    proximity = spec["common_weight"]
    combined = (1 - proximity) * signal + proximity * common(signal)
    return persist(combined * spec["direction"], spec["threshold"])


def targets(panel, spec):
    if tuple(spec["symbols"]) != panel.symbols or spec["seconds"] != panel.seconds:
        raise ValueError("模型的品种或周期不匹配")
    if spec["kind"] in ("adaptive", "ensemble"):
        from .adaptive import adaptive_targets

        return adaptive_targets(panel, spec)
    f = factors(panel)
    x = regression_features(f) if spec["kind"] == "ridge" else None
    output = decide(underlying(f, spec, x), spec)
    output[:336] = 0
    return output


def candidates(panel, train_end):
    f = factors(panel)
    labels = [k for k in f if k.startswith(("m", "t", "b")) and k != "body"]
    configs = [dict(kind="rule", key=k) for k in labels]
    configs.extend(
        dict(kind="vote", keys=keys)
        for keys in [["m6", "m24", "t48"], ["t48", "t96", "b168"], ["m96", "m168", "t336"]]
    )
    x = regression_features(f)
    for horizon in (6, 24, 72, 168):
        configs.append(dict(kind="ridge", model=fit(panel, x, horizon, train_end)))
    for config in configs:
        signal = underlying(f, config, x)
        for weight in (0.0, 0.65, 1.0):
            combined = (1 - weight) * signal + weight * common(signal)
            for margin in (0.25, 0.75, 1.25) if config["kind"] != "vote" else (0.0, 0.6):
                side = persist(combined, margin)
                side[:336] = 0
                for direction in (1, -1):
                    spec = dict(
                        config,
                        common_weight=weight,
                        threshold=margin,
                        direction=direction,
                        seconds=panel.seconds,
                        symbols=list(panel.symbols),
                    )
                    yield spec, side * direction
