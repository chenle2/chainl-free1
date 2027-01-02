from __future__ import annotations

from itertools import product

import numpy as np

from .feedback import require
from .risk_frontier import difference, scaled
from .risk_paths import Route


def strategies(spec):
    variants = [tuple(spec["原版"])]
    for family in spec["家族"]:
        ratios = [0.0] if family < 0 else spec["补充"]
        for fraction, ratio, take, stop, risk in product(
            spec["复投"], ratios, spec["止盈"], spec["止损"], spec["日损率"]
        ):
            variants.append((family, 1, fraction, ratio, take, stop, risk))
    require(len(variants) == len(set(variants)) and tuple(spec["主项"]) in variants, "试验组合重复或遗漏")
    return variants


def configure(raw, enabled, action, settings, spec):
    k, _, f, p, take, cut, loss = action
    require(
        0 < cut <= settings[6]
        and 0 < loss <= settings[7]
        and take >= spec["目标"]
        and settings[1] == spec["杠杆"]
        and settings[2] == spec["名义"],
        "保护或总仓位越界",
    )
    actual = np.ones_like(enabled) if k < 0 else enabled
    prior = scaled(raw, actual, f, p, spec)
    cfg = settings.copy()
    cfg[3], cfg[5], cfg[6], cfg[7] = f, take, cut, loss
    plan = prior.calendar.copy()
    plan[:, 6] = take
    plan[:, 7] *= loss / spec["日损"]
    require((plan[:, 7] <= spec["日损"] + 1e-9).all() and np.all(plan[:, 4] <= spec["名义"]), "日损约束失效")
    return Route(raw.orders, raw.permitted, plan, raw.active), cfg


def compare(base, new):
    result = difference(base, new)
    if new[0]:
        return [*result, None, None, None, 0]
    minute = new[10] - base[10]
    bottom = base[13] - new[13]
    slack = None if new[12] is None or base[12] is None else base[12] - new[12]
    safe = result[-1] and minute <= 1e-7 and bottom <= 1e-7 and (slack is None or slack <= 1e-7)
    return [*result, minute, bottom, slack, int(safe)]


def nomination(data, profiles):
    records = []
    result = []
    for i, item in data.items():
        if i == 0:
            continue
        valid = len(item) == 4 and all(not r[0] for r in item)
        if not valid:
            continue
        comparison = [compare(u, v) for u, v in zip(data[0], item, strict=True)]
        merit = min(row[0] / (24 * target[2]) for row, target in zip(comparison, item, strict=True))
        accepted = sum(int(v[5]) for v in comparison)
        risk = max(max(r[1:5]) for r in comparison)
        records.append([i, profiles[i][0], accepted, risk, merit])
    for kind in sorted({z[1] for z in records}):
        group = [v for v in records if v[1] == kind]
        valid = [v for v in group if v[2] == 4]
        if valid:
            result.append(max(valid, key=lambda v: (v[-1], -v[0]))[0])
        else:
            result.append(min(group, key=lambda v: (-v[2], v[3], -v[4], v[0]))[0])
    return result, records
