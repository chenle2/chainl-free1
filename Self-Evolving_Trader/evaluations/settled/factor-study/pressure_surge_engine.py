from __future__ import annotations
import numpy as np
from numba import njit
from pressure_engine import assigned, reduce20
from pressure_taper_engine import early_exit, guard_inventory
from pressure_shock_execution import reduce_cap, local_order, accounting
from sim.volume_allocation import match_volume


@njit(cache=True)
def adjust_at(
    now,
    seen,
    observed,
    mode,
    matched,
    current,
    mark,
    step,
    minimum,
    expires,
    stage,
    cap,
    responses,
    age,
    counts,
):
    requested = 0.0
    pool = 0.0
    active = False
    for j in range(20):
        if now >= expires[j]:
            stage[j] = -1
            cap[j] = np.inf
        short = max(-current[j], 0.0)
        cap[j] = min(cap[j], short) if stage[j] >= 0 else np.inf
        level = int(observed[seen, j + 2]) - 1 if seen >= 0 else -1
        if level >= 0:
            expires[j] = now + age
            if level > stage[j]:
                counts[0] += 1.0
                size = min(short, cap[j])
                if matched == 0:
                    next_size = reduce_cap(size, stage[j], level, step[j], minimum[j])
                    cap[j] = min(size, next_size)
                    if size > cap[j] + step[j] * 1.0e-7:
                        assert 0.0 < mark[j] < np.inf
                        requested += (size - cap[j]) * mark[j]
                        counts[1] += 1.0
                else:
                    cap[j] = size
                stage[j] = level
        active |= stage[j] >= 0
        if matched and short > 0.0 and 0.0 < mark[j] < np.inf:
            pool += min(short, cap[j]) * mark[j]
    if not matched:
        if mode == 2:
            responses[now] = requested
        counts[2] += requested
        return active
    requested = responses[now]
    if requested <= 0.0:
        return active
    share = min(1.0, requested / max(1.0e-10, pool))
    assigned_amount = 0.0
    for j in range(20):
        size = min(cap[j], max(-current[j], 0.0))
        if size <= 0.0 or not 0.0 < mark[j] < np.inf:
            continue
        lots = round(size / step[j])
        take = min(lots, round(lots * share))
        if take * step[j] < minimum[j] - step[j] * 1.0e-8:
            continue
        limit = (lots - take) * step[j]
        if limit < minimum[j]:
            limit = 0.0
        assigned_amount += (size - limit) * mark[j]
        stage[j] = max(0, stage[j])
        cap[j] = limit
        expires[j] = max(expires[j], now + age)
        counts[1] += 1.0
        active = True
    counts[2] += assigned_amount
    counts[3] += requested
    return active


@njit(cache=True)
def execute_hour(
    start,
    t,
    mode,
    matched,
    wait,
    age,
    observed,
    mark,
    feed,
    prior,
    requested,
    lot,
    limit,
    raw,
    lag,
    duration,
    deadline,
    expires,
    stage,
    cap,
    responses,
    counts,
):
    step, minimum, notional = lot[0], lot[1], lot[2]
    begin = t * 60
    active = expires.max() > begin
    earliest = max(start * 60, begin - 1 - wait)
    last = begin + deadline - 1 - wait
    if mode and last > earliest:
        for k in range(earliest, last):
            if active:
                break
            active = observed[k, 0] > 0
        if matched and not active:
            active = responses[begin : begin + deadline].max() > 0.0
    grid = np.zeros((20, 60), dtype=np.int64)
    if not active:
        cut = raw[:, lag : lag + duration]
        held, _, _, d, _ = match_volume(
            prior,
            requested,
            step,
            minimum,
            notional,
            limit,
            0.25,
            0.01,
            cut[:, :, 0],
            cut[:, :, 1:3],
            cut[:, :, 3:5],
        )
        grid[:, lag : lag + duration] = d
        return held, grid
    counts[6] += 1.0
    current = prior.copy()
    aim = requested.copy()
    previous = prior.copy()
    window = (notional, raw[:, :, 0], raw[:, :, 1:3], raw[:, :, 3:5])
    for k in range(deadline):
        now = begin + k
        seen = now - 1 - wait
        if seen < start * 60:
            seen = -1
        inside = lag <= k < lag + duration
        old = now - 1 if now > start * 60 else now
        enabled = adjust_at(
            now,
            seen,
            observed,
            mode,
            matched,
            current,
            mark[old],
            step,
            minimum,
            expires,
            stage,
            cap,
            responses,
            age,
            counts,
        )
        if not enabled and not inside:
            continue
        for j in range(20):
            if aim[j] < -cap[j]:
                if aim[j] < min(0.0, current[j]) - step[j] * 1.0e-7:
                    counts[4] += 1.0
                aim[j] = -cap[j]
        previous[:] = current
        current, change = local_order(
            previous, aim, cap, step, minimum, limit, window, feed[k], k, inside, counts
        )
        grid[:, k] = change
        for j in range(20):
            if change[j] == 0:
                continue
            if not inside:
                counts[7] += 1.0
            if stage[j] >= 0 and change[j] > 0 and previous[j] < 0.0:
                counts[8] += 1.0
            size = abs(change[j]) * step[j]
            assert size <= 0.01 * feed[k, j, 1 + int(change[j] > 0)] + step[j] * 1.0e-7
            assert abs(previous[j] + change[j] * step[j] - current[j]) <= step[j] * 1.0e-5
    return current, grid


@njit(cache=True)
def enact(
    hour,
    raw,
    exits,
    lots,
    spans,
    weights,
    depth,
    risk,
    feed,
    mark,
    observed,
    initial,
    ceiling,
    lag,
    mode,
    paired,
    wait,
    age,
    responses,
    delivery,
    terminal,
):
    n = len(hour)
    cash = initial
    total = np.zeros(20)
    net = np.zeros(20)
    planned = np.zeros(20)
    pnl = np.zeros(n)
    trace = np.zeros((n, 20, 4))
    values = np.empty(n * 60)
    accounts = np.zeros((n, 4))
    counts = np.zeros((n, 9))
    flags = np.zeros(3)
    assert lag in (3, 10)
    assert len(observed) == n * 60 and len(responses) == n * 60 and len(mark) == n * 60
    for month in range(12):
        first, last = spans[month]
        prior = np.zeros(20)
        reserved = np.zeros(20)
        locked = np.zeros(20, dtype=np.bool_)
        expires = np.zeros(20, dtype=np.int64)
        stage = np.full(20, -1, dtype=np.int64)
        cap = np.full(20, np.inf)
        step = lots[month, 0]
        minimum = lots[month, 1]
        for t in range(first, last):
            end = t + 1 == last
            frame = hour[t]
            limit = 0.98 * min(cash, ceiling)
            for j in range(20):
                total[j] = abs(prior[j] * frame[j, 6])
            gross = reduce20(total)
            assigned(
                frame,
                prior,
                limit,
                weights[t],
                step,
                minimum,
                lots[month, 2],
                0.01,
                planned,
                True,
                True,
                gross,
            )
            early_exit(prior, planned, last - t, 8, 3, 1, 6, depth[t], step, minimum, locked)
            guard_inventory(prior, planned, risk[t], frame[:, 0], step, minimum, limit, 2, 0.05, flags)
            real = np.where(frame[:, 5] > 0.0, prior, 0.0)
            deadline = 18 if end else 60
            duration = min(15, deadline - lag)
            filled, orders = execute_hour(
                first,
                t,
                mode,
                paired,
                wait,
                age,
                observed,
                mark,
                feed[t],
                real,
                planned,
                lots[month],
                limit,
                raw[t],
                lag,
                duration,
                deadline,
                expires,
                stage,
                cap,
                responses,
                counts[t],
            )
            start = t * 60
            values[start : start + 60] = cash
            for j in range(20):
                net[j], reserved[j] = accounting(
                    frame[j],
                    prior[j],
                    filled[j],
                    step[j],
                    reserved[j],
                    orders[j],
                    feed[t, :, j],
                    mark[start : start + 60, j],
                    exits[month, j],
                    end,
                    terminal if t == delivery else 0,
                    start,
                    values,
                    accounts[t],
                    trace[t, j],
                )
                if not np.isfinite(net[j]):
                    return 1, t, j, pnl, values, accounts, trace, counts
            pnl[t] = reduce20(net)
            cash += pnl[t]
            if cash <= 0.0:
                return 2, t, -1, pnl, values, accounts, trace, counts
            if end:
                assert abs(values[start + 59] - cash) < 1.0e-5
            prior = filled
    return 0, -1, -1, pnl, values, accounts, trace, counts
