from __future__ import annotations

import numpy as np

from .feedback import require


def block_weights(lengths, width, samples, rng):
    require(samples > 1 and width > 0 and all(n >= width for n in lengths), "抽样参数无效")
    blocks = []
    for length in lengths:
        sizes = np.full((length + width - 1) // width, width, dtype=int)
        sizes[-1] = length - width * (len(sizes) - 1)
        start = rng.integers(length, size=(samples, len(sizes)))
        stop = start + sizes
        rows = np.arange(samples)[:, None]
        change = np.zeros((samples, length), dtype=np.int32)
        np.add.at(change, (rows, start), 1)
        np.add.at(change, (rows, stop % length), -1)
        change[:, 0] += (stop >= length).sum(1).astype(int)
        counts = np.cumsum(change, axis=1, dtype=np.int32)
        require((counts >= 0).all() and (counts.sum(axis=1) == length).all(), "抽样天数错误")
        for i in (0, samples - 1):
            indices = np.concatenate(
                [np.arange(a, b) % length for a, b in zip(start[i], stop[i], strict=True)]
            )
            np.testing.assert_array_equal(np.bincount(indices, minlength=length), counts[i])
        blocks.append(counts)
    return np.concatenate(blocks, axis=1)


def bounds(delta, lengths, width, samples, seed, confidence):
    require(np.isfinite(delta).all() and len(delta) == sum(lengths), "配对日收益不完整")
    require(0.5 < confidence < 1, "置信度无效")
    weights = block_weights(lengths, width, samples, np.random.default_rng(seed))
    simulated = (weights.astype(float) / (24 * len(delta))) @ delta
    original = delta.mean(axis=0) / 24.0
    error = simulated.std(axis=0, ddof=1)
    active = error > 1e-12
    require(active.any(), "所有方案均未改变收益")
    standardized = (simulated[:, active] - original[active]) / error[active]
    threshold = float(np.quantile(standardized.max(axis=1), confidence))
    joint = np.minimum(original, 0.0)
    single = joint.copy()
    single[active] = original[active] - np.quantile(standardized, confidence, axis=0) * error[active]
    joint[active] = original[active] - threshold * error[active]
    require(np.all(joint <= single + 1e-12), "联合区间校验失败")
    return single, joint, threshold
