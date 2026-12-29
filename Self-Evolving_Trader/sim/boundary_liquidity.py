from __future__ import annotations

import numpy as np

from .feedback import require


def predicted_depth(clock, ranges, tape, names, lots, selected, params):
    n = len(clock)
    require(
        len(tape) == len(names) == len(selected) == n
        and selected.shape[1] == 2
        and (np.diff(clock) == 3600).all(),
        "边界数据时间错位",
    )
    final = ((clock + params["偏移"]) // 3600) % 24 == 23
    switches = np.zeros(n, dtype=bool)
    switches[ranges[:, 1] - 1] = True
    boundary = final | switches
    depth = np.full((n, 2), np.nan)
    count = np.zeros((n, 2), dtype=np.int64)
    for m, (a, b) in enumerate(ranges):
        for h in np.flatnonzero(boundary[a:b]) + a:
            begin = max(a, h - params["回看"])
            for slot, value in enumerate(selected[h]):
                if not value:
                    continue
                column = abs(int(value)) - 1
                step = lots[m, 0, column]
                if not 0 < step < np.inf:
                    continue
                direction = int(value < 0)
                data = tape[begin:h, -params["每小时末段"] :, column]
                qty = data[:, :, 1 + direction]
                nominal = data[:, :, 3 + direction]
                matching = names[begin:h, column] == names[h, column]
                valid = (
                    np.isfinite(qty)
                    & np.isfinite(nominal)
                    & (qty >= 0)
                    & (nominal >= 0)
                    & ((qty == 0) == (nominal == 0))
                )
                keep = matching & valid.all(1)
                count[h, slot] = keep.sum()
                if count[h, slot] < params["最少"]:
                    continue
                units = qty[keep]
                volume = np.floor(units * params["参与"] / step + 1e-9) * step
                price = np.divide(nominal[keep], units, out=np.zeros_like(volume), where=units > 0)
                allowed = np.sort((volume * price).sum(axis=1))
                depth[h, slot] = allowed[int(params["分位"] * (len(allowed) - 1))]
    return boundary, switches, depth, count


def boundary_plan(selected, permitted, indicators, threshold, mode):
    require(0 <= mode <= 8 and threshold > 0, "未知的到期退出方案")
    boundary, switch, depth, _ = indicators
    factor = {4: 1, 6: 3}.get(mode, 2)
    fragile = ((selected != 0) & (~np.isfinite(depth) | (depth < threshold * factor))).any(1)
    gate = np.zeros_like(boundary)
    if mode == 1 or mode == 3:
        gate = boundary
    elif mode == 2:
        gate = switch
    elif mode in (4, 5, 6, 7):
        gate = boundary & fragile
    elif mode == 8:
        gate = switch & fragile
    choices = selected.copy()
    access = permitted.copy()
    access[gate] = 0
    if mode not in (1, 7):
        choices[gate] = 0
    require(np.array_equal(choices[~boundary], selected[~boundary]), "非边界仓位变化")
    choices.setflags(write=False)
    access.setflags(write=False)
    return choices, access, gate
