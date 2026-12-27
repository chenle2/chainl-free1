from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from multiprocessing import get_context
import csv
import numpy as np

from sim.group_ledger import frozen, read
from sim.net_rate import weights
from weekday_check import sample_month, FOLDER, FEES, utc, timestamp, month_edges, write_csv
from weekday_orders import keep, DEST
from weekday_protection import execute, CHOICES
from conflicting_inputs import choices

NAMES = ("持仓相对全体", "方向冲突停用")


def reference():
    with (FOLDER / "conflict.csv").open(encoding="utf-8-sig") as stream:
        return {
            (r[0], int(r[1]), r[2]): float(r[7])
            for r in list(csv.reader(stream))[1:]
            if r[2] in NAMES and r[3] == "常规"
        }


def arms_extended(mo, base):
    picked = {}
    for label, score in choices(mo.view):
        if label not in NAMES:
            continue
        picked[label] = weights(score, 1, "both", 2)
        if len(picked) == 2:
            break
    assert list(picked) == list(NAMES)
    assert all(np.isfinite(r).all() and r.shape == base.shape for r in picked.values())
    return picked


def prepare(bounds):
    month, market, base = sample_month(bounds)
    table = reference()
    book = defaultdict(dict)
    data = []
    p = market.view.panel
    for name, weight in arms_extended(market, base).items():
        for phase in range(48):
            origin = market.initial + phase
            dates = p.time[origin:]
            schedule = (np.arange(len(dates)) % 48 == 0) & (
                (dates // 86400 + 3) % 7 != CHOICES[month, phase][1]
            )
            schedule[0] = True
            report, pnl, ledger = execute(market, weight, origin, 1, schedule, 10000.0, FEES[0], 10000.0)
            assert report[6] < 0 and abs(report[0] - table[month, phase, name]) < 1e-6
            held = ledger[:, 2:]
            orders = np.diff(held, axis=0, prepend=np.zeros_like(held[:1]))
            count = expired = 0
            for i, j in zip(*np.where(abs(orders * p.open[origin:]) > 1e-7)):
                if not market.view.live[origin + i, j]:
                    expired += 1
                    continue
                keep(book, utc(dates[i]), p.symbols[j], orders[i, j], p.open[origin + i, j], name)
                count += 1
            for j in np.flatnonzero(held[-1]):
                keep(book, utc(market.end - 1), p.symbols[j], -held[-1, j], p.close[-1, j], name)
                count += 1
            assert count + expired == report[4] + np.count_nonzero(held[-1])
            data.append(
                [month, phase, name, int(schedule.sum()), len(pnl), report[0], report[1], count, expired]
            )
    print(month, len(book), len(data), flush=True)
    return {k: list(v.values()) for k, v in book.items()}, data


def merge(collections):
    together = defaultdict(dict)
    for ledger in collections:
        for name, orders in ledger.items():
            for tag, t, sym, delta, px in orders:
                assert sym + "_" + t[:10] == name
                keep(together, t, sym, delta, px, tag)
    return {k: list(v.values()) for k, v in together.items()}


def main():
    tasks = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(prepare, tasks))
    all_rows = sum([v[1] for v in records], [])
    assert len(all_rows) == 3456
    write_csv(
        FOLDER / "extended-orders.csv",
        ["月份", "启动", "策略", "调仓次数", "小时", "参考收益", "回撤", "笔数", "到期"],
        all_rows,
    )
    for y in (2024, 2025, 2026):
        prefix = f"week{y}"
        extra = {k: v for mapping, _ in records for k, v in mapping.items() if int(k[-10:-6]) == y}
        original = read(DEST / (prefix + "-requests.json"))
        total = merge((original, extra))
        frozen(DEST / (prefix + "-combined-requests.json"), total)
        print(y, len(original), len(extra), len(total), sum(map(len, total.values())), flush=True)


if __name__ == "__main__":
    main()
