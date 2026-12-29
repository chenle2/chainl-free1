from __future__ import annotations

import numpy as np
from numba import njit

from .feedback import require
from .leveraged_day import simulate


@njit(cache=True)
def horizons(clock, ranges, lots, market, tape, mark, risk, cfg, lengths, first, last):
    width = market.shape[1]
    shape = (last - first, width, 2, len(lengths))
    outcome = np.zeros(shape)
    status = np.full(shape, -2, dtype=np.int8)
    flags = np.zeros(shape, dtype=np.int8)
    selected = np.zeros((len(clock), 2), dtype=np.int64)
    permitted = np.zeros((len(clock), width))
    state = np.empty(5)
    ledger = np.zeros((1, 17))
    bounds = np.zeros((1, 2), dtype=np.int64)
    month = 0
    for h in range(first, last):
        while h >= ranges[month, 1]:
            month += 1
        today = (clock[h] + int(cfg[14])) // 86400
        remaining = 24 - (clock[h] + int(cfg[14])) // 3600 % 24
        end = min(ranges[month, 1], h + remaining)
        bounds[0, 0] = h
        for j in range(width):
            if not market[h, j, 5] > 0:
                continue
            permitted[h, j] = 1
            for direction in range(2):
                side = 2 * direction - 1
                if side < 0 and not risk[h, j] <= 0:
                    continue
                for k in range(len(lengths)):
                    until = min(end, h + lengths[k])
                    stop = min(until + 1, end)
                    bounds[0, 1] = stop
                    selected[h:until, 0] = side * (j + 1)
                    ledger[:] = 0
                    ledger[0, 11] = np.inf
                    state[0] = state[1] = state[3] = cfg[0]
                    state[2] = state[4] = 0
                    code, _, _ = simulate(
                        clock,
                        bounds,
                        lots[month : month + 1],
                        market,
                        tape,
                        mark,
                        selected,
                        permitted,
                        cfg,
                        h,
                        stop,
                        state,
                        today,
                        ledger,
                    )
                    selected[h:until, 0] = 0
                    assert ledger[0, 5] <= 1
                    if code == 0 and ledger[0, 5] == 0:
                        code = -1
                    index = h - first, j, direction, k
                    status[index] = code
                    if code != 0:
                        continue
                    net = state[0] - cfg[0]
                    assert abs(net - ledger[0, 2] + ledger[0, 3] + ledger[0, 4]) < 1e-6
                    outcome[index] = net
                    flags[index] = (
                        int(ledger[0, 8] > 0) + 2 * int(ledger[0, 12] == 1) + 4 * int(ledger[0, 12] == -1)
                    )
            permitted[h, j] = 0
    return outcome, status, flags


def subsets(choice, weights, names, excluded, threshold):
    require(
        len(choice) == len(weights) == len(names) and weights.shape == names.shape and choice.shape[1] == 2,
        "决策对应错误",
    )
    sides = np.array([-1, 1])[None, None, :]
    assets = np.arange(1, names.shape[1] + 1)[None, :, None]
    targets = (choice[:, None, 0, None] == assets * sides) | (choice[:, None, 1, None] == assets * sides)
    eligible = names[:, :, None] != excluded
    positive = weights[:, :, None] * sides
    return (
        np.ones_like(targets),
        positive > 0,
        positive < 0,
        targets,
        np.broadcast_to(targets.any(axis=2, keepdims=True), targets.shape),
        positive >= threshold,
        np.broadcast_to(eligible, targets.shape),
        eligible & targets,
    )


def summarize_days(outcome, status, groups, goal):
    require(
        outcome.shape == status.shape and outcome.shape[0] % 24 == 0 and outcome.ndim == 4, "日内窗口错误"
    )
    ndays = len(outcome) // 24
    results = []
    wins = []
    ok = status == 0
    reaches = ok & (outcome >= goal)
    for select in groups:
        require(select.shape == status.shape[:3], "候选符号数量错误")
        active = select[:, :, :, None]
        valid = ok & active
        hits = valid & reaches
        values = np.where(valid, outcome, -np.inf).reshape(ndays, -1)
        arg = np.argmax(values, axis=1)
        got = values[np.arange(ndays), arg]
        index = np.where(got > 0, arg, -1)

        def total(mask):
            return mask.reshape(ndays, -1).sum(1)

        eligible = (status != -2) & active
        days = np.stack(
            [
                total(eligible),
                total((status == -1) & active),
                total(valid),
                total((status == 1) & active),
                total((status == 2) & active),
                total((status == 3) & active),
                total(hits),
                np.maximum(0.0, got),
                index,
            ],
            axis=1,
        )
        require(np.array_equal(days[:, 0], days[:, 1:6].sum(1)), "候选执行分类不完整")
        require(np.array_equal(days[:, 7] >= goal, days[:, 6] > 0), "达标天数不符")
        results.append(days)
        wins.append(hits.any(axis=(2, 3)))
    return np.stack(results, axis=1), np.stack(wins, axis=1)
