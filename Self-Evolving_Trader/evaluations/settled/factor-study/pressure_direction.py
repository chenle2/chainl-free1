from __future__ import annotations
import sys
import numpy as np
from pressure_batch import experiment
from pressure_flow import settled, settings
from pressure_short import exact
from sim.group_ledger import read
from pressure_audit import HOME

KEY = "44404c3c6286730c3236e7ac9d57897885c03be6646a0fb9c77e52c7b2d35771"
CHOICES = read(HOME / "direction-10.json")["design"]["参数"]


def condition(data):
    a = np.nan_to_num(data)
    daily = np.tanh(a[:, 4] / 0.04)
    week = np.tanh(a[:, 2] / 0.08)
    fraction = np.clip((a[:, 7] - 0.5) * 2.0, -1.0, 1.0)
    flow = np.tanh(a[:, 15] / 0.06)
    return np.column_stack(
        (
            np.tanh(a[:, 1] / 0.03),
            week,
            daily,
            np.tanh(a[:, 5] / 0.10),
            fraction,
            np.clip(a[:, 6] - a[:, 7], -1.0, 1.0),
            flow,
            np.clip(a[:, 19] / 0.10, 0.0, 1.0) * daily,
            np.tanh(a[:, 21] / 0.3),
            -np.tanh(a[:, 23] / 0.5),
            -np.tanh(a[:, 25] / 0.0007),
            (daily + week + fraction + flow) / 4.0,
        )
    )


def adjust(w, signals, preserve, limit):
    balance = w.sum(1)
    amount = np.where(balance * signals < 0.0, np.minimum(1.0, abs(signals)) * limit, 0.0)[:, None]
    support = np.where((signals > 0.0)[:, None], 1.0, -1.0)
    weak = np.maximum(-w * support, 0.0)
    strong = np.maximum(w * support, 0.0)
    if not preserve:
        return w + support * weak * amount
    volume = weak.sum(1, keepdims=True)
    wanted = volume * amount
    size = strong.sum(1, keepdims=True)
    spare = np.maximum(0.0, 0.25 * (strong > 1.0e-10).sum(1, keepdims=True) - size)
    shifted = np.minimum(wanted, spare)
    result = exact(strong, size + shifted, strong)
    less = weak * (1.0 - shifted / np.maximum(volume, 1.0e-10))
    new = np.where(shifted > 1.0e-12, support * (result - less), w)
    np.testing.assert_allclose(abs(new).sum(1), abs(w).sum(1), atol=1.0e-8, rtol=0.0)
    return new


def propose(data):
    basic = np.concatenate(
        [settled(data.targets[a:b, 0], data.series[ix]) for ix, (a, b) in enumerate(data.spans)], axis=1
    )
    effect = condition(data.inputs)
    output = list(basic)
    for j, move, shape in CHOICES:
        model = adjust(basic[2], effect[:, j] * (1.0 if move == "顺向" else -1.0), shape == "资金转移", 0.25)
        output.append(model)
    return np.stack(output)


if __name__ == "__main__":
    experiment("direction-10", __file__, KEY, propose, settings, {0: 0}, int(sys.argv[1]))
