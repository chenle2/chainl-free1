from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from weekday_check import sample_month, utc, timestamp, month_edges, FOLDER, write_csv, FEES
from weekday_protection import execute, allocations, CHOICES
from sim.group_ledger import frozen

DEST = Path("evaluations/settled/carry-share/execution")
CANDIDATES = (("本起点", "原调仓"), ("本起点", "弱日跳过"), ("共同", "保留首次调仓"))


def keep(mapping, stamp, symbol, qty, ref, arm):
    date = symbol + "_" + stamp[:10]
    key = (stamp, qty > 0)
    if key not in mapping[date] or abs(qty) > abs(mapping[date][key][3]):
        mapping[date][key] = [arm, stamp, symbol, float(qty), float(ref)]


def run(bounds):
    tag, mo, raw = sample_month(bounds)
    jobs = defaultdict(dict)
    rows = []
    p = mo.view.panel
    for phase in range(48):
        first = mo.initial + phase
        times = p.time[first:]
        days = (times[::48] // 86400 + 3) % 7
        for typ, weak in zip(("本起点", "共同"), CHOICES[tag, phase]):
            for label, proposed, when, n in allocations(raw, mo, first, 1, days, weak):
                if (typ, label) not in CANDIDATES:
                    continue
                metrics, path, inv = execute(mo, proposed, first, 1, when, 10000.0, FEES[0], 10000.0)
                held = inv[:, 2:]
                orders = np.diff(held, axis=0, prepend=np.zeros_like(held[:1]))
                trades = 0
                expired = 0
                for i, j in zip(*np.where(abs(orders * p.open[first:]) > 1.0e-7)):
                    if not mo.view.live[first + i, j]:
                        expired += 1
                        continue
                    keep(jobs, utc(times[i]), p.symbols[j], orders[i, j], p.open[first + i, j], label)
                    trades += 1
                for col, qty in enumerate(held[-1]):
                    if abs(qty) > 1.0e-10:
                        keep(jobs, utc(mo.end - 1), p.symbols[col], -qty, p.close[-1, col], label)
                        trades += 1
                assert trades + expired == metrics[4] + np.count_nonzero(held[-1])
                rows.append([tag, phase, label, n, len(path), metrics[0], metrics[1], trades, expired])
    print(tag, len(jobs), sum(len(v) for v in jobs.values()), flush=True)
    return {k: list(s.values()) for k, s in jobs.items()}, rows


if __name__ == "__main__":
    calendar = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn")) as pool:
        output = list(pool.map(run, calendar))
    rows = sum((r[1] for r in output), [])
    write_csv(
        FOLDER / "baseline.csv",
        ["月", "启动", "策略", "跳过次数", "小时", "参考收益", "最大月内回撤", "成交量次", "到期"],
        rows,
    )
    for y in range(2024, 2027):
        data = {k: v for record, _ in output for k, v in record.items() if int(k[-10:-6]) == y}
        frozen(DEST / f"week{y}-requests.json", data)
        print(y, len(data), sum(len(v) for v in data.values()))
