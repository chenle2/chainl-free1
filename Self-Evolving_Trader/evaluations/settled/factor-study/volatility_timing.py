from __future__ import annotations
from pathlib import Path
from collections import deque
import math
import numpy as np
from sim.group_ledger import read
from sim.regime_observation import digest
from shared_ledger import ROOT

KEY = "ff4cd7ce36edfad1da68b75cb114b9efc575a7a399ccb01d553cd383adc9c361"
OUT = ROOT / "planned-volatility"
PLAN = ROOT / "planned-volatility.json"
RULE = read(PLAN)["design"]
PRINCIPAL = 10000.0
NAMES = RULE["models"]
SIZES = dict(zip(NAMES, RULE["limits"], strict=True))
TARGETS = RULE["budgets"]
TITLES = RULE["rules"]
HOUR = 3600
LABELS = "时间 截止 上限 资料缺失 总目标 净目标 短期波动 长期波动 主波动 单币独立波动 历史记录 七日前可用 原比例 双期限 先前平均 延后一周 低档 高档 长期 短期"


def check():
    info = read(PLAN)
    assert digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in info["sources"].items())
    assert (
        TARGETS == [10, 5, 20]
        and len(TITLES) == 8
        and SIZES == {"regime-half": 2500, "relative-ratio-buffer": 5000}
    )


def volatility(v, index, weights, limit):
    p = v.panel
    asset = np.flatnonzero(abs(weights) > 1.0e-9)
    assert len(p.symbols) == len(weights) == 20
    if not len(asset):
        return True, 0.0, 0.0, 0.0, 0.0, 0.0
    window = slice(index - 168, index + 1)
    values = p.close[window][:, asset]
    volume = v.volume[index, asset]
    if not (
        np.isfinite(values).all()
        and (values > 0.0).all()
        and v.live[window][:, asset].all()
        and np.isfinite(volume).all()
        and (volume >= 0.0).all()
    ):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    assert values.shape == (169, len(asset)) and p.time[index] - p.time[index - 168] == 168 * HOUR
    cap = np.minimum(0.25 * limit * 0.98, volume * 0.0025)
    q = np.clip(weights[asset] * limit * 0.98, -cap, cap)
    changes = values[1:] / values[:-1] - 1.0
    exposure = changes @ q
    weekly = exposure.std(ddof=1)
    recent = exposure[-24:].std(ddof=1)
    diagonal = math.sqrt(float((changes.std(axis=0, ddof=1) ** 2) @ (q**2)))
    return True, float(abs(q).sum()), float(q.sum()), float(recent), float(weekly), diagonal


def ratio(sigma, target):
    return target / sigma if sigma > target else 1.0


def schedule_for(months, code, phase):
    previous = {}
    history = deque()
    records = []
    schedules = [[] for _ in TITLES]
    for a, b, v, weights, active in months:
        cut = np.flatnonzero(active)
        assert np.all(cut % 6 == phase) and len(active) == len(v.panel.time) - 960
        estimates = np.ones((len(TITLES), len(cut)))
        for j, k in enumerate(cut):
            position = int(k) + 960
            now = int(v.panel.time[position])
            latest = position - 2
            cutoff = int(v.panel.time[latest]) + HOUR
            assert cutoff == now - HOUR
            known, amount, net, fast, slow, single = volatility(v, latest, weights[latest], SIZES[code])
            peak = max(fast, slow)
            while history and history[0][0] < now - 720 * HOUR:
                history.popleft()
            assert not history or history[-1][0] < now
            current = ratio(peak, 10.0) if known else 0.5
            mean = math.fsum(r[1] for r in history) / len(history) if history else 0.5
            prior = now - 168 * HOUR
            late = previous.get(prior, 0.5)
            factors = [
                1.0,
                current,
                mean,
                late,
                *(
                    [ratio(peak, 5.0), ratio(peak, 20.0), ratio(slow, 10.0), ratio(fast, 10.0)]
                    if known
                    else [0.5] * 4
                ),
            ]
            assert all(0.0 < s <= 1 for s in factors)
            records.append(
                [
                    now,
                    cutoff,
                    SIZES[code],
                    int(not known),
                    amount,
                    net,
                    fast,
                    slow,
                    peak,
                    single,
                    len(history),
                    int(prior in previous),
                    *factors,
                ]
            )
            estimates[:, j] = factors
            previous[now] = current
            history.append((now, current))
        for tag, coefficients in enumerate(estimates):
            revised = weights.copy()
            revised[cut + 958] *= coefficients[:, None]
            assert (abs(revised[cut + 958]).sum(axis=1) <= 1.000001).all()
            schedules[tag].append((a, b, v, revised, active))
    return schedules, records
