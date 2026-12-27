from __future__ import annotations
from itertools import product
import math
from pathlib import Path
import numpy as np
from family_report import ROOT
from sim.regime_observation import digest
from sim.group_ledger import read

KEY = "07cba735e4a060e7f85500dc6ae2907ea31f255fc9451c5ec7ddba54442d51a0"
PLAN = ROOT / "selective-short-review.json"
HOME = ROOT / "selective-short-review"
DESIGN = read(PLAN)["design"]
TITLES = DESIGN["plans"]
NAMES = ("ridge-short", "regime-half")


def check():
    assert digest(PLAN) == KEY and len(TITLES) == 9
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["sources"].items())


def halve(q, mask, tick, lot):
    qty = np.floor(abs(q) * 0.5 / tick + 1.0e-8) * tick
    keep = np.copysign(np.where(qty < lot, 0.0, qty), q)
    return np.where(mask & (abs(keep - q) + 1.0e-9 >= lot), keep, q)


def proportional(q, amount, price, tick, lot):
    if amount <= 1.0e-8:
        return q.copy()
    short = np.flatnonzero(q < -1.0e-9)
    assert 1 <= len(short) <= len(q)
    value = -q[short] @ price[short]
    assert 0 < amount <= value + 1.0e-6
    raw = -q[short] * amount / value
    candidates = []
    for i, j in enumerate(short):
        lower = math.floor(raw[i] / tick[j] + 1.0e-8)
        upper = math.ceil(raw[i] / tick[j] - 1.0e-8)
        options = set()
        for lots in (lower, upper, 0 if lower * tick[j] < lot[j] else lower):
            delta = lots * tick[j]
            if delta <= 0:
                options.add(0.0)
            elif delta + 1e-9 >= lot[j] and delta <= -q[j] + 1.0e-8:
                options.add(delta if -q[j] - delta >= lot[j] else -q[j])
        candidates.append(sorted(options or [0.0]))
    if len(short) > 10:

        def rank(z):
            a = np.array(z)
            return abs(a @ price[short] - amount), abs(a - raw) @ price[short], z

        chosen = np.asarray(min(product(*candidates), key=rank))
    else:
        variants = np.array(list(product(*candidates)))
        assert variants.shape[1] == len(short)
        total = variants @ price[short]
        distance = abs(variants - raw) @ price[short]
        idx = np.lexsort((distance, abs(total - amount)))[0]
        chosen = variants[idx]
    goal = q.copy()
    goal[short] += chosen
    return np.where(abs(goal) < 1.0e-8, 0.0, goal)


def select(q, price, relative, imbalance, step, minimum, version):
    if version == 0:
        return q.copy()
    if version == 1:
        return halve(q, abs(q) > 1.0e-10, step, minimum)
    held = q * price < -400.0
    price_level = 0.85 if version == 2 else 0.0
    flow_level = {5: 0.02, 6: 0.03}.get(version, 0.025)
    eligible = held.copy()
    if version != 7:
        eligible &= relative > price_level
    if version != 8:
        eligible &= imbalance > flow_level
    primary = halve(q, eligible, step, minimum)
    if version != 4:
        return primary
    return proportional(q, abs(primary - q) @ price, price, step, minimum)
