from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from assemble import ARCHIVE, POOLS, ROOT
from position_limits import arrange
from sim.basket import utc, timestamp
from sim.participant_weights import priorities
from sim.position_signals import load
from sim.rate_fit import month_edges, sample
from sim.rate_audit import write_csv


def compare(key):
    left, right = key
    period = utc(left)[:7]
    view, first = sample(POOLS[int(period[:4])], "20", left, right)
    o = load(ARCHIVE, view.panel).entries
    rows = []
    for use_large in (True, False):
        raw = -o[:, :, 4]
        if use_large:
            raw = raw + o[:, :, 3]
        valid = np.isfinite(raw) & view.live
        n = valid.sum(1, keepdims=True).clip(1)
        mean = np.where(valid, raw, 0).sum(1, keepdims=True) / n
        delta = np.where(valid, raw - mean, 0.0)
        scale = np.sqrt((delta**2).sum(1, keepdims=True) / n)
        score = delta / scale.clip(1.0e-9)
        for bonus in (0.0, 0.25):
            checked = 0
            missing = 0
            for phase in range(6):
                t = first + phase - 2
                reference = arrange(score, valid, 6, t, bonus, False, False)
                old = np.zeros(len(view.panel.symbols))
                for i in range(t, len(score) - 2, 6):
                    if not np.isfinite(o[i, :, [3, 4]]).all() or not np.all(view.live[i]):
                        missing += 1
                        old = reference[i]
                        continue
                    values = priorities(np.exp(o[i, :, 3]), np.exp(o[i, :, 4]), use_large, old, bonus)
                    if not np.array_equal(values, reference[i]):
                        raise ValueError(
                            (period, utc(view.panel.time[i]), use_large, bonus, phase, reference[i], values)
                        )
                    checked += 1
                    old = values
            rows.append([period, use_large, bonus, checked, missing])
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=12, mp_context=get_context("spawn")) as pool:
        samples = sum(pool.map(compare, month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))), [])
    write_csv(
        ROOT / "ranking-checked.csv",
        ["月份", "使用大户持仓", "原持仓评分优先幅度", "逐项核对次数", "缺少完整20个合约次数"],
        samples,
    )
    print("tested", sum(s[3] for s in samples), sum(s[4] for s in samples))
