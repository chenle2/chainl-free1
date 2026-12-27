from __future__ import annotations
import sys
import numpy as np
from pressure_phase import arms, smooth
from pressure_batch import experiment

KEY = "37d2053a2fd451aa2924f90f37baa0b73b0db653a2c8f66a8a8b0851e3b2b16b"


def exact(raw, total, original):
    assert (raw >= 0).all() and (original >= 0).all()
    portion = np.where(raw.sum(1, keepdims=True) > 1.0e-12, raw, original).copy()
    target = total.copy()
    result = np.zeros_like(portion)
    for _ in range(20):
        left = np.maximum(target - result.sum(1, keepdims=True), 0.0)
        next = left * portion / np.maximum(portion.sum(1, keepdims=True), 1.0e-14)
        step = np.minimum(next, 0.25 - result)
        step = np.maximum(step, 0.0)
        result += step
        portion[result >= 0.25 - 1.0e-13] = 0.0
        if float(abs(target - result.sum(1, keepdims=True)).max()) < 1.0e-10:
            break
    np.testing.assert_allclose(result.sum(1, keepdims=True), target, rtol=0, atol=1.0e-8)
    return result


def adjust(current, observed, alpha):
    history = np.where(current > 0.0, np.maximum(observed, 0.0), 0.0)
    ratio = np.minimum(1.0, current.sum(1, keepdims=True) / np.maximum(history.sum(1, keepdims=True), 1.0e-8))
    return (1.0 - alpha) * current + alpha * history * ratio


def short_month(w):
    old = arms(w)
    short = np.maximum(-w, 0.0)
    long = np.maximum(w, 0.0)
    total = short.sum(1, keepdims=True)

    def make(width, a):
        return long - adjust(short, -smooth(w, width), a)

    six = smooth(w, 6)
    reduced = adjust(short, -six, 0.5)
    placed = exact(reduced, total, short)
    combo = long - reduced
    np.testing.assert_allclose(combo, old[6], rtol=0.0, atol=1.0e-10)
    long_hold = exact(adjust(long, six, 0.5), long.sum(1, keepdims=True), long)
    previous = np.vstack([short[: min(6, len(w))], short[:-6]]) if len(w) > 6 else short.copy()
    arm = [
        w,
        combo,
        long - exact(short, reduced.sum(1, keepdims=True), short),
        long - placed,
        old[7],
        adjust(long, six, 0.5) - reduced,
        make(3, 0.5),
        make(12, 0.5),
        make(24, 0.5),
        make(48, 0.5),
        make(6, 0.25),
        make(6, 0.75),
        make(6, 1.0),
        make(12, 0.75),
        make(24, 0.75),
        long_hold - reduced,
        long - np.minimum(short, reduced),
        long - exact(np.maximum(short, reduced), total, short),
        long - np.where(short > previous, reduced, short),
        long - np.where(short < previous, reduced, short),
        long - short * 0.99,
        long - short * 0.95,
        long - short * 0.9,
    ]
    for idx, result in enumerate(arm):
        if idx == 0:
            continue
        result[abs(result) < 1.0e-11] = 0.0
        result /= np.maximum(abs(result).sum(1), 1.0)[:, None]
    return np.stack(arm)


def propose(data):
    by_month = []
    for a, b in data.spans:
        w = data.targets[a:b, 0]
        candidate = short_month(w)
        np.testing.assert_allclose(candidate[:, :173], short_month(w[:173]), rtol=0.0, atol=1.0e-9)
        by_month.append(candidate)
    return np.concatenate(by_month, axis=1)


if __name__ == "__main__":
    experiment("short-02", __file__, KEY, propose, None, {0: 0, 1: 6, 4: 7}, int(sys.argv[1]))
