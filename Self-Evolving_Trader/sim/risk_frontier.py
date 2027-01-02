from __future__ import annotations

import numpy as np

from .feedback import require
from .risk_paths import Route


def scaled(route, regular, fraction, share, spec):
    require(
        0 <= fraction <= 0.25 and len(regular) == len(route.calendar) and regular.dtype == np.bool_,
        "资金规则不正确",
    )
    require(0 <= share <= 1 and (share > 0 or regular.all()), "新增额度不在范围内")
    policy = route.calendar.copy()
    policy[:, 5] = fraction
    policy[~regular, 4] = spec["名义"] * share
    policy[~regular, 7] = spec["日损"] * share
    require((policy[:, 4] <= spec["名义"]).all() and (policy[:, 7] <= spec["日损"]).all(), "风险额度扩大")
    return Route(route.orders, route.permitted, policy, route.active)


def difference(base, new):
    require(len(base) == len(new) and base[2] == new[2] and not base[0], "缺少共同完整基线")
    if new[0]:
        return [None] * 5 + [0]
    delta = [new[5] - base[5], new[7] - base[7], base[8] - new[8], base[9] - new[9], new[11] - base[11]]
    require(np.isfinite(delta).all(), "未结算的收益")
    passed = delta[0] > 1e-7 and max(delta[1:]) <= 1e-7
    return [*delta, int(passed)]


def select(pairs, settings):
    require(
        pairs.ndim == 3 and pairs.shape[1:] == (2, 6) and len(settings) == len(pairs), "风险筛选形状不一致"
    )
    valid = np.isfinite(pairs).all((1, 2))
    positive = pairs[:, :, 0].min(1) > 1e-7
    ok = valid & positive & (pairs[:, :, 5] == 1).all(1)
    excess = np.maximum(pairs[:, :, 1:5].max((1, 2)), 0.0)
    gain = pairs[:, :, 0].min(1)
    sources = np.asarray([r[0] for r in settings])
    choices = []
    for k in sorted(set(sources)):
        accept = np.flatnonzero((sources == k) & ok)
        rejected = np.flatnonzero((sources == k) & valid & positive)
        if len(accept):
            chosen = accept[np.argmax(gain[accept])]
        elif len(rejected):
            chosen = rejected[np.lexsort((-gain[rejected], excess[rejected]))[0]]
        else:
            continue
        choices.append(int(chosen))
    return choices, ok
