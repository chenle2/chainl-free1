from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from index_source import decode
from participants import columns
from sim.basket import timestamp, utc
from sim.position_signals import load
from sim.rate_fit import month_edges, sample
from sim.rate_learning import training
from sim.ridge_signal import columns as primary


ROOT = Path("evaluations/settled/factor-study")
POOLS = {y: Path(f"evaluations/full/liquid-{y}") for y in range(2021, 2026)} | {2026: Path("evaluations/liquid")}
ARCHIVE = Path("evaluations/positioning/positioning.sqlite3")
CACHE = ROOT / "monthly"


@lru_cache(maxsize=512)
def index_data(name, period):
    raw = ROOT / "index" / f"{name}-1h-{period}.zip"
    if not raw.exists():
        fallback = raw.parent / "fallback.json"
        if not fallback.exists():
            return None
        extra = json.loads(fallback.read_text()).get(raw.name)
        if extra is None:
            return None
        payload = raw.with_suffix(".json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != extra["sha256"]:
            raise ValueError("指数补充数据摘要不一致")
        rows = json.loads(payload)
        return np.asarray([[r[0] // 1000, *map(float,r[1:5])] for r in rows])
    payload = raw.read_bytes()
    if hashlib.sha256(payload).hexdigest() != raw.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"{name} {period} 摘要有变")
    return decode(payload, period)


def align(panel, first):
    index = np.full_like(panel.close, np.nan)
    for column, symbol in enumerate(panel.symbols):
        days = panel.time[first - 192::24]
        periods = {utc(t)[:7] if t < timestamp("2026-12-01") else utc(t)[:10] for t in days}
        for key in sorted(periods):
            block = index_data(symbol, key)
            if block is None:
                continue
            rows = panel.time.searchsorted(block[:, 0])
            ok = (rows < len(index)) & (block[:, 0] >= panel.time[0]) & (block[:, 4] > 0)
            if not np.array_equal(panel.time[rows[ok]], block[ok, 0]):
                raise ValueError("指数与合约数据时间不相同")
            index[rows[ok], column] = block[ok, 4]
    return index


def apply_patches(panel, index):
    directory = ROOT / "patches"
    receipts = json.loads((directory/"receipts.json").read_text())
    replaced = 0
    for name, report in receipts.items():
        if "error" in report or report["symbol"] not in panel.symbols:
            continue
        if panel.time[-1] < report["start"] or panel.time[0] >= report["start"]+86400:
            continue
        payload=(directory/name).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=report["sha256"]:
            raise ValueError("指数补充数据文件已变化")
        j=panel.symbols.index(report["symbol"])
        for row in json.loads(payload):
            t = row[0]//1000
            if t not in report["missing"] or not panel.time[0]<=t<=panel.time[-1]:
                continue
            i=panel.time.searchsorted(t)
            if panel.time[i]!=t or row[6] != row[0]+3599999:
                raise ValueError("补充时间与合约时刻不一致")
            if np.isfinite(index[i,j]):
                continue
            index[i,j]=float(row[4])
            replaced+=1
    return replaced


def assemble(dates):
    begin, end = dates
    period = utc(begin)[:7]
    view, first = sample(POOLS[int(period[:4])], "20", begin, end)
    p = view.panel
    watch = load(ARCHIVE, p)
    index = align(p, first)
    apply_patches(p, index)
    keys, tags, added = columns(p, watch.entries, index, view.live)
    floor = first - 3
    cut = (first + len(p.time)) // 2
    short = p.cut(int(p.time[0]), int(p.time[cut]))
    _, _, check = columns(short, watch.entries[:cut], index[:cut], view.live[:cut])
    np.testing.assert_array_equal(check, added[:cut])
    names, data = primary(p)
    full = np.concatenate([data, added], axis=-1)
    train = training(view, full, first, 1, 6, 48, 24)
    if train.end > end - 86400:
        raise ValueError("当月训练标签在隔离时间内")
    save = CACHE / f"{period}.npz"
    with save.with_suffix(".tmp").open("wb") as out:
        np.savez_compressed(
            out, labels=names+tags, groups=["core"]*len(names)+keys, x=train.x, y=train.y,
            end=train.end, scoring=full[floor:], symbols=p.symbols, stamps=p.time[floor:],
            first=first, start=begin, until=end,
        )
    save.with_suffix(".tmp").replace(save)
    use = slice(first - 2, len(view.live)-2)
    live = view.live[use]
    valid = np.isfinite(index[use]) & live
    oi = np.isfinite(watch.entries[use, :, 0]) & live
    accounts = np.isfinite(watch.entries[use, :, 2:5]).all(axis=2) & live
    trade = (p.volume[use] > 0) & live
    gaps = np.abs(np.log(p.close[use][valid] / index[use][valid]))
    rows = [period, len(train.y), utc(train.end), int(live.sum()), int(valid.sum()), int(oi.sum()),
            int(accounts.sum()), int(trade.sum()), int(np.sum(gaps > .25)), float(np.max(gaps)),
            int((valid.sum(axis=1) >= 16).sum()), len(live)]
    print(*rows, flush=True)
    return rows


def main(workers, stop):
    CACHE.mkdir(exist_ok=True, parents=True)
    tasks = month_edges(timestamp("2023-01-01"), stop)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(assemble, tasks))
    with (ROOT / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["月份", "训练样本", "最晚训练标签", "活跃合约小时", "指数有效", "持仓量有效", "账户比有效", "成交量有效",
                         "指数偏差超过阈值", "最大绝对对数偏差", "指数至少16个可用合约小时", "全部小时"])
        writer.writerows(rows)
    print("months", len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--end", type=timestamp, default="2026-12-25")
    args = cli.parse_args()
    main(args.workers, args.end)
