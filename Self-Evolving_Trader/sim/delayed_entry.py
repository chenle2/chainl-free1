from __future__ import annotations

import numpy as np

from .feedback import require


def age_of_target(target, spans):
    side = np.sign(target)
    same = np.zeros_like(target, dtype=bool)
    same[1:] = side[:-1] * side[1:] > 0
    for first, last in spans:
        if last > first:
            same[first] = False
    now = np.arange(len(target))[:, None]
    return now - np.maximum.accumulate(np.where(same, 0, now), axis=0)


def pause_rate(target, forecast, spans, previous):
    rates = np.zeros(len(target))
    for first, last in spans:
        if first == last:
            continue
        rates[first:last] = previous
        active = target[first:last] != 0
        signals = forecast[first:last][active]
        previous = float(np.mean(signals > 0)) if len(signals) else 0.0
    return rates, previous


def suppress(age, scores, rates, clock, mode, duration, seeds):
    require(age.shape == scores.shape and len(clock) == len(rates) == len(age), "暂停数据未对齐")
    if mode == 1:
        return scores > 0.0
    if mode in (2, 3, 4):
        return age < duration
    if mode in (5, 6):
        return (scores > 0.0) & (age < duration)
    require(7 <= mode < 7 + len(seeds), "暂停方式无效")
    require(np.all(np.diff(clock) == 3600), "分组时钟不连续")
    seed = np.random.SeedSequence([seeds[mode - 7], int(clock[0])])
    draws = np.random.default_rng(seed).random(age.shape)
    return draws < rates[:, None]


def breaches(nav, start, initial, limit):
    require(start % 60 == 0 and limit > 0 and len(nav) > 0, "日损区间异常")
    offset = ((start + 28800) // 60) % 1440
    days = np.r_[0, np.arange(1440 - offset, len(nav), 1440)]
    opening = np.r_[initial, nav[days[1:] - 1]]
    require(np.isfinite(opening).all(), "日初缺价，无法复核")
    bottoms = np.fmin.reduceat(nav, days)
    losses = opening - bottoms
    require(np.isfinite(losses).all(), "整日缺少有效权益")
    result = []
    for n in np.flatnonzero(losses >= limit):
        first = int(days[n])
        last = int(min(first + (1440 - offset if first == 0 else 1440), len(nav)))
        path = opening[n] - nav[first:last]
        hit = first + int(np.flatnonzero(path >= limit)[0])
        worst = first + int(np.nanargmax(path))
        price = initial if hit == 0 else nav[hit - 1]
        previous = float(opening[n] - price)
        result.append((first, hit, worst, opening[n], previous, opening[n] - nav[hit], losses[n]))
    return result, float(max(0.0, losses.max()))


def mark_cost(price, quantity, tick, cost):
    return abs(quantity) * (price * cost + max(price * 0.0002, tick / 2.0))


def decompose(minute, args, exits, cfg):
    h, offset = divmod(minute, 60)
    stamp = int(args[0][h]) + offset * 60
    selected = exits[(exits[:, 9] <= stamp) & (exits[:, 0] >= stamp)]
    fee = cfg[3] / 10000
    cost = (cfg[3] + cfg[4]) / 10000
    details = []
    for e in selected:
        j = int(e[1])
        opening = e[9] == stamp
        closing = e[0] == stamp
        qty = -e[3]
        prev = args[5][h if offset else h - 1, (offset - 1) % 60, j, 3] if not opening else e[6]
        mark = args[5][h, offset, j, 3]
        tick = args[3][h, j, 4]
        paid = 0 if opening or offset else qty * args[3][h, j, 2]
        fees = (abs(qty) * e[6] * fee if opening else 0) + (e[5] if closing else 0)
        before = 0 if opening else mark_cost(prev, qty, tick, cost)
        after = 0 if closing else mark_cost(mark, qty, tick, cost)
        change = qty * (mark - prev)
        fill = qty * (e[4] - mark) if closing else 0.0
        net = change + fill + before - after - paid - fees
        details.append(
            [
                j,
                qty,
                int(e[9]),
                e[6],
                int(e[10]),
                int(e[0]),
                e[4],
                int(e[2]),
                prev,
                mark,
                change,
                fill,
                before - after,
                paid,
                fees,
                net,
                qty * (e[4] - mark) - e[5] if not closing else 0.0,
            ]
        )
    return details
