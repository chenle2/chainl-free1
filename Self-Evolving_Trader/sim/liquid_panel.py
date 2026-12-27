from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

import numpy as np

from .basket import Panel, readonly, timestamp, utc
from .net_rate import from_frame


def fetch(db, funding, info, symbol, grid):
    left = int(grid[0])
    end = int(grid[-1]) + 3600
    bound = info["delivery"]
    rows = db.execute(
        """SELECT time,open,high,low,close,tick_volume,taker_buy_volume FROM bars
             WHERE source='binance' AND symbol=? AND interval='1h' AND time>=? AND time<? ORDER BY time""",
        (symbol, left, min(bound, end)),
    ).fetchall()
    data = np.asarray(rows, dtype=float)
    expected = grid[grid < bound]
    if len(data) != len(expected) or not np.array_equal(data[:, 0], expected):
        actual = data[:, 0] if len(data) else []
        missing = np.setdiff1d(expected, actual)
        raise ValueError(f"{symbol} 缺失 {len(missing)} 小时，首个缺口 {utc(missing[0])}")
    if not len(rows):
        raise ValueError(f"{symbol} 交易期为空")
    values = np.zeros((len(grid), 7))
    values[: len(data), :6] = data[:, 1:]
    if len(data) < len(grid):
        settlement = db.execute(
            """SELECT close FROM bars WHERE source='binance' AND symbol=?
            AND interval='1h' AND time=?""",
            (symbol, bound),
        ).fetchone()
        values[len(data) :, :4] = settlement[0] if settlement else data[-1, 4]
    events = funding.execute(
        """SELECT ms,rate,mark FROM payments WHERE symbol=? AND ms>=? AND ms<? ORDER BY ms""",
        (symbol, left * 1000, min(bound, end) * 1000),
    ).fetchall()
    dates = [left] + [ms // 1000 for ms, _, _ in events] + [min(bound, end)]
    gaps = np.diff(dates)
    if gaps.max() > 8 * 3600 + 60:
        raise ValueError(
            f"{symbol} 资金费率间隔异常 {int(gaps.max())} 秒，始于 {utc(dates[int(gaps.argmax())])}"
        )
    for ms, rate, mark in events:
        i = (ms // 1000 - left) // 3600
        values[i, 6] += rate * (mark or values[i, 0])
    return values


def pack(root):
    pool = json.loads((root / "pool.json").read_text())
    limits = json.loads((root / "bars.json").read_text())
    raw = {}
    errors = []
    with (
        closing(readonly(root / "bars-1h.sqlite3")) as db,
        closing(readonly(root / "funding.sqlite3")) as funding,
    ):
        for symbol, name in enumerate(sorted(limits)):
            info = pool["meta"][name]
            span = limits[name]
            try:
                grid = np.arange(span["start"], span["end"] + 3600, 3600, dtype=np.int64)
                records = fetch(db, funding, info, name, grid)
                key = f"s{symbol}"
                raw[key + "_price"] = np.rint(records[:, :4] * 1e9).astype(np.int64).T
                raw[key + "_volume"] = records[:, 4:6].T.copy()
                raw[key + "_carry"] = records[:, 6]
            except (KeyError, ValueError, sqlite3.Error) as exc:
                errors.append(name)
                print(name, exc, flush=True)
    if errors:
        raise ValueError(f"{len(errors)} 个合约数据不完整")
    tmp = root / "panel.tmp"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **raw)
    tmp.replace(root / "panel.npz")


@lru_cache(maxsize=1)
def cached_data(path):
    with np.load(path, allow_pickle=False) as db:
        return dict(db.items())


def price_increments(meta, names, grid):
    ticks = np.asarray([meta[s]["tick"] for s in names], dtype=float)
    if not np.all(np.isfinite(ticks) & (ticks > 0)):
        raise ValueError("合约价格单位无效")
    if not any(meta[s].get("tick_history") for s in names):
        return ticks
    series = np.broadcast_to(ticks, (len(grid), len(names))).copy()
    for j, s in enumerate(names):
        last = -1
        for change in meta[s].get("tick_history", ()):
            if not 0 < change["tick"] < np.inf or change["at"] <= last:
                raise ValueError("价格单位或生效时间异常")
            series[grid >= change["at"], j] = change["tick"]
            last = change["at"]
    return series


def load_universe(root, names, start, end):
    pool = json.loads((root / "pool.json").read_text())
    limits = json.loads((root / "bars.json").read_text())
    keys = {name: f"s{i}" for i, name in enumerate(sorted(limits))}
    grid = np.arange(start, end, 3600, dtype=np.int64)
    values = np.zeros((len(grid), len(names), 7))
    available = np.ones((len(grid), len(names)), dtype=bool)
    cache = root / "panel.npz"
    for j, s in enumerate(names):
        info = pool["meta"][s]
        available[:, j] = grid < info["delivery"]
        if cache.exists():
            archive = cached_data(cache)
            i = (start - limits[s]["start"]) // 3600
            part = slice(i, i + len(grid))
            if i < 0 or limits[s]["end"] + 3600 < end:
                raise ValueError(f"{s} 时间范围不足")
            k = keys[s]
            values[:, j, :4] = archive[k + "_price"][:, part].T / 1e9
            values[:, j, 4:6] = archive[k + "_volume"][:, part].T
            values[:, j, 6] = archive[k + "_carry"][part]
        else:
            with (
                closing(readonly(root / "bars-1h.sqlite3")) as db,
                closing(readonly(root / "funding.sqlite3")) as f,
            ):
                values[:, j] = fetch(db, f, info, s, grid)
    if not np.isfinite(values).all() or np.any(values[:, :, :4] <= 0) or np.any(values[:, :, 4:6] < 0):
        raise ValueError("合约行情缓存含无效价格或成交量")
    ticks = price_increments(pool["meta"], names, grid)
    return replace(
        from_frame(Panel(tuple(names), grid, 3600, *np.moveaxis(values, 2, 0), ticks), pool["meta"]),
        live=available,
    )


def liquid_market(root: Path, start, stop, count):
    pool = json.loads((root / "pool.json").read_text())
    selected = next(row for row in pool["cohorts"] if timestamp(row["asof"]) == start)
    if timestamp(selected["source_end"]) >= start:
        raise ValueError("成交额必须来自已完成的时段")
    return load_universe(root, selected["symbols"][:count], start - 40 * 86400, stop)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    args = cli.parse_args()
    pack(args.state)
