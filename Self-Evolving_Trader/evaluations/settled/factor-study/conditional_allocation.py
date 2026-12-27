from __future__ import annotations
from collections import deque
import math
from statistics import median
from pathlib import Path
import numpy as np
from family_report import ROOT
from sim.group_ledger import read
from sim.regime_observation import digest
from volatility_timing import volatility

KEY = "41fd28627888b70d5196e0c8a9140455918d862a468ccc2dd74f59dc50183a50"
SPEC = ROOT / "review-allocation.json"
DIR = ROOT / "review-allocation"
LABELS = read(SPEC)["design"]["rules"]
HOUR = 3600
DEFAULT = 1.0 / 3.0
LOW = 1.0 / 6.0
HIGH = 1.0 / 2.0
SIGNALS = "时间 行情截止 当月终点 有效 波动记录 反弹波动 留仓波动 反弹分位 留仓分位 状态 对照差 同状态数 同状态均值 同状态中位 总体数 总体均值 总体中位 同状态最近到期 总体最近到期 偏高 偏低 条件复盘 整体复盘 一周前 平均比例"


def check():
    assert digest(SPEC) == KEY and len(LABELS) == 11
    assert all(digest(Path(k)) == v for k, v in read(SPEC)["sources"].items())


def quantile(window, key, value):
    values = [v[key] for v in window]
    return (sum(n < value for n in values) + 0.5 * sum(n == value for n in values)) / len(values)


def tag(weights_a, weights_b):
    buffer = deque()
    parts = []
    offset = 0
    for left, right in zip(weights_a, weights_b, strict=True):
        first, until, v, reg, live = left
        _, _, other, relative, active = right
        assert (
            left[:2] == right[:2] and v.panel.symbols == other.panel.symbols and np.array_equal(live, active)
        )
        for pos in np.flatnonzero(live):
            i = 960 + int(pos)
            t = int(v.panel.time[i])
            assert v.panel.time[i - 2] + HOUR == t - HOUR
            known_a, _, _, recent_a, past_a, _ = volatility(v, i - 2, reg[i - 2], 3750)
            known_b, _, _, recent_b, past_b, _ = volatility(v, i - 2, relative[i - 2], 3750)
            a = max(recent_a, past_a)
            b = max(recent_b, past_b)
            while buffer and buffer[0][0] < t - 720 * HOUR:
                buffer.popleft()
            valid = bool(known_a and known_b)
            current = -2
            rank_a = rank_b = None
            if valid and len(buffer) >= 32:
                rank_a = quantile(buffer, 1, a)
                rank_b = quantile(buffer, 2, b)
                current = 1 if rank_a - rank_b >= 0.25 else -1 if rank_b - rank_a >= 0.25 else 0
            parts.append(
                (t, int(until), valid, len(buffer), a, b, rank_a, rank_b, current, int(offset + pos))
            )
            if valid:
                buffer.append((t, a, b))
        offset += len(live)
    assert all(right[0] - left[0] >= 6 * HOUR for left, right in zip(parts, parts[1:]))
    return parts


def prefer(records):
    n = len(records)
    if n == 0:
        return DEFAULT, 0, None, None, None
    values = [r[2] for r in records]
    mean = math.fsum(values) / n
    mid = median(values)
    selection = DEFAULT
    if n >= 8:
        if mean > 1.0e-7 and mid > 1.0e-7:
            selection = HIGH
        elif mean < -1.0e-7 and mid < -1.0e-7:
            selection = LOW
    return selection, n, mean, mid, records[-1][0] + 6 * HOUR


def learn(records, large, small):
    lookup = {}
    recent = deque()
    outcomes = deque()
    decisions = []
    shares = {}
    delta = large - small
    for t, until, known, used, a, b, r1, r2, state, idx in records:
        while outcomes and outcomes[0][0] < t - 90 * 24 * HOUR:
            outcomes.popleft()
        while recent and recent[0][0] < t - 720 * HOUR:
            recent.popleft()
        settled = [w for w in outcomes if w[0] + 6 * HOUR <= t - HOUR]
        same = [w for w in settled if state != -2 and w[1] == state]
        pick, n, avg, central, deadline = prefer(same)
        pooled, total, base, center, completed = prefer(settled)
        high = HIGH if state == 1 else LOW if state == -1 else DEFAULT
        low = LOW if state == 1 else HIGH if state == -1 else DEFAULT
        old = lookup.get(t - 168 * HOUR, DEFAULT)
        mean = math.fsum(share for when, share in recent) / len(recent) if recent else DEFAULT
        if state == -2:
            pick = pooled = old = mean = DEFAULT
        chosen = [high, low, pick, pooled, old, mean]
        assert all(LOW - 1e-8 <= v <= HIGH + 1e-8 for v in chosen)
        assert all(when is None or when <= t - HOUR for when in (deadline, completed))
        shares[t] = chosen
        lookup[t] = pick
        recent.append((t, pick))
        pnl = None
        if t + 6 * HOUR <= until:
            assert idx + 6 <= len(delta)
            pnl = float(delta[idx : idx + 6].sum())
            if known:
                outcomes.append((t, state, pnl))
        decisions.append(
            [
                t,
                t - HOUR,
                until,
                int(known),
                used,
                a,
                b,
                r1,
                r2,
                state,
                pnl,
                n,
                avg,
                central,
                total,
                base,
                center,
                deadline,
                completed,
                *chosen,
            ]
        )
    return decisions, shares


def combine(first, second, policy, version):
    data = []
    for left, right in zip(first, second, strict=True):
        a, b, v, w, live = left
        z = right[3]
        pair = w.copy()
        indices = np.flatnonzero(live) + 958
        if version == 1:
            weights = np.full(len(indices), LOW)
        else:
            weights = np.asarray([policy[int(v.panel.time[i + 2])][version - 5] for i in indices])
        pair[indices] = weights[:, None] * w[indices] + (1.0 - weights[:, None]) * z[indices]
        assert (abs(pair[indices]).sum(1) <= 1.000001).all() and (abs(pair[indices]) <= 0.250001).all()
        data.append((a, b, v, pair, live))
    return data
