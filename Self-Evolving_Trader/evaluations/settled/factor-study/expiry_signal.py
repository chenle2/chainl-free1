from __future__ import annotations
from pathlib import Path
import numpy as np
from sim.market_state import signals
from sim.basket import utc
from sim.group_ledger import read
from sim.regime_observation import digest
from family_report import ROOT

KEY = "3be0deb991617d2fa542e59cd5285dff8ddc2a21515243906245228bd15df9d5"
PLAN = ROOT / "late-signals.json"
DIR = ROOT / "late-signals"
DESIGN = read(PLAN)["design"]
NAMES = DESIGN["roles"]
ARMS = DESIGN["actions"]
POINTS = "时点 上次调仓 小时槽 持仓合计 净敞口 六小时动量 六小时上涨份额 成交失衡 波动比 三十分钟前反向数 三十分钟前持仓变动 十五分钟前反向数 十五分钟前持仓变动 原警告 允许 上次交易时刻"
HOUR = 3600


def check():
    assert digest(PLAN) == KEY and len(NAMES) == 2 and len(ARMS) == 6
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["sources"].items())


def observed(v, n, quote):
    p = v.panel
    assert len(p.symbols) == 20 and n == 960
    context = signals(p, np.full((*p.close.shape, 4), np.nan))
    col = {k: context.matrix[:, j] for j, k in enumerate(context.labels)}
    slot = np.arange(n, len(p.time))
    ix = slot - 2
    impulse = col["market_6"][ix]
    breadth = col["breadth_6"][ix] + 0.5
    flow = col["aggression"][ix]
    ratio = col["relative_risk"][ix]
    source = quote(utc(p.time[n])[:7])
    late = np.full((len(slot), 2, 20), np.nan)
    for j, name in enumerate(p.symbols):
        archive = source.markets[name]
        for k, offset in enumerate((30, 15)):
            before = p.time[slot] - (offset + 1) * 60
            opening = (before - archive.opening) // 60
            valid = (opening >= 0) & (opening < len(archive.bars))
            indices = opening[valid].astype(int)
            assert np.all(archive.opening + indices * 60 + 60 == p.time[slot][valid] - offset * 60)
            late[valid, k, j] = archive.bars[indices, 3]
    prior = p.close[ix]
    available = (np.lib.stride_tricks.sliding_window_view(v.live, 7, axis=0)[ix - 6]).all(axis=(1, 2))
    volume = (np.lib.stride_tricks.sliding_window_view(p.volume > 0, 6, axis=0)[ix - 5]).all(axis=(1, 2))
    assert np.all(p.time[ix] + 7200 == p.time[slot])
    return impulse, breadth, flow, ratio, prior, late, available & volume


def confirmation(recent, base, held, sign):
    if not np.isfinite(recent).all() or (recent <= 0.0).any():
        return None, None
    changes = recent - base
    return int(np.count_nonzero(sign * changes < 0)), float(held @ changes)


def candidate(sign, momentum, up, pressure, risk):
    adverse = sign * momentum < -0.85
    persistence = sign * (up - 0.5) < -0.15
    against = sign * pressure < -0.025
    extreme = persistence and against and risk > 1.6
    return bool(adverse and (persistence or against) and not extreme)


def quantity(view, held):
    sizes = np.floor(0.5 * abs(held) / view.step + 1.0e-8) * view.step
    q = np.copysign(np.where(sizes >= view.minimum, sizes, 0.0), held)
    q[abs(q - held) + 1.0e-9 < view.minimum] = held[abs(q - held) + 1.0e-9 < view.minimum]
    return q


class Filter:
    def __init__(self, v, active, data, variant):
        self.v = v
        self.active = active
        self.data = data
        self.mode = variant
        self.pending = None
        self.changed = False
        self.origin = None
        self.history = []
        self.last = 0
        self.holds = 0
        self.blind = 0

    def __call__(self, k, held, positions, pnl):
        t = int(self.v.panel.time[k + 960])
        if self.pending is not None:
            prior, expected = self.pending
            if np.any(abs(prior - held) > self.v.step * 1.0e-7):
                self.changed = True
                self.last = expected
            self.pending = None
        if self.active[k]:
            self.changed = False
            self.origin = t
            return None
        if self.origin is None or self.changed:
            return None
        self.holds += 1
        impulse, rise, flow, ratio, older, late, available = self.data
        if not available[k]:
            self.blind += 1
            return None
        balance = float(held @ older[k])
        gross = float(abs(held) @ older[k])
        if not (gross > 800.0 and abs(balance) > 3500.0):
            return None
        sign = 1 if balance > 0 else -1
        if not candidate(sign, impulse[k], rise[k], flow[k], ratio[k]):
            return None
        wide, mark = confirmation(late[k, 1], older[k], held, sign)
        slow, earlier = confirmation(late[k, 0], older[k], held, sign)
        breadth = wide is not None and wide >= 11
        adverse = mark is not None and mark < -1.0e-7
        prior = slow is not None and slow >= 11 and earlier < -1.0e-7
        enabled = bool([False, True, breadth, adverse, breadth and adverse, prior][self.mode])
        self.history.append(
            [
                t,
                self.origin,
                (t - self.origin) // HOUR,
                gross,
                balance,
                impulse[k],
                rise[k],
                flow[k],
                ratio[k],
                slow,
                earlier,
                wide,
                mark,
                1,
                int(enabled),
                self.last,
            ]
        )
        if not enabled:
            return None
        target = quantity(self.v, held)
        self.pending = held.copy(), t
        return self.mode, target
