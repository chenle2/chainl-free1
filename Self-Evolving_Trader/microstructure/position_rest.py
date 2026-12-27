from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from sim.basket import timestamp, utc
from web.binance_feed import _get
from .positioning import FIELDS


COLUMNS = {
    "openInterestHist": ("sumOpenInterest", "sumOpenInterestValue"),
    "topLongShortAccountRatio": ("longShortRatio",),
    "topLongShortPositionRatio": ("longShortRatio",),
    "globalLongShortAccountRatio": ("longShortRatio",),
    "takerlongshortRatio": ("buySellRatio",),
}


def align(rows, start, end):
    if start % 300 or end % 300 or end <= start:
        raise ValueError("持仓查询时段必须与五分钟边界对齐")
    values = np.full(((end - start) // 300, len(FIELDS)), np.nan, dtype="<f4")
    column = 0
    for endpoint, fields in COLUMNS.items():
        # 主动买卖比接口给出区间起点，日归档使用区间终点。
        shift = 300 if endpoint == "takerlongshortRatio" else 0
        seen = set()
        for entry in rows[endpoint]:
            ms = int(entry["timestamp"])
            stamp = ms // 1000 + shift
            if not start <= stamp < end:
                continue
            if ms % 300000 or stamp in seen:
                raise ValueError(f"{endpoint} 的时间戳重复或偏离采样边界")
            seen.add(stamp)
            i = (stamp - start) // 300
            for j, field in enumerate(fields):
                value = float(entry[field])
                if endpoint == "takerlongshortRatio" and float(entry.get("sellVol", 0)) > 0:
                    value = float(entry["buyVol"]) / float(entry["sellVol"])
                if np.isfinite(value) and value > 0:
                    values[i, column + j] = value
        column += len(fields)
    return values


def retrieve(symbol, start, end, delay):
    if end > time.time() or end - start > 40 * 3600:
        raise ValueError("单次查询范围须为已结束的 40 小时以内")
    rows = {}
    for endpoint in COLUMNS:
        params = dict(
            symbol=symbol, period="5m", startTime=(start - 300) * 1000, endTime=end * 1000 - 1, limit=500
        )
        rows[endpoint] = _get("/futures/data/" + endpoint, params)
        time.sleep(delay)
    return align(rows, start, end)


def update(file, symbols, first, end, delay):
    times = np.arange(first, end, 300, dtype=np.int64)
    data = np.full((len(times), len(symbols), len(FIELDS)), np.nan, dtype="<f4")
    if file.is_file():
        with np.load(file, allow_pickle=False) as cached:
            if tuple(cached["symbols"]) != tuple(symbols):
                raise ValueError("持仓覆盖的合约发生变化")
            _, i, j = np.intersect1d(times, cached["time"], return_indices=True)
            data[i] = cached["observed"][j]
    for index, symbol in enumerate(symbols):
        missing = np.flatnonzero(~np.isfinite(data[:, index]).all(axis=1))
        if not len(missing):
            continue
        cursor = int(missing[0])
        last = int(missing[-1]) + 1
        while cursor < last:
            finish = min(cursor + 480, last)
            begin = int(times[cursor])
            stop = int(times[finish - 1]) + 300
            fresh = retrieve(symbol, begin, stop, delay)
            current = data[cursor:finish, index]
            np.copyto(current, fresh, where=np.isfinite(fresh))
            cursor = finish
    temporary = file.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, time=times, symbols=symbols, observed=data)
    temporary.replace(file)
    return data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--delay", type=float, default=0.45)
    args = cli.parse_args()
    if args.start >= args.end or args.start % 300 or args.end % 300 or args.delay < 0:
        cli.error("持仓采集日期或请求间隔无效")
    names = json.loads(args.model.read_text())["spec"]["symbols"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    observed = update(args.out, names, args.start, args.end, args.delay)
    coverage = np.isfinite(observed).all(axis=2)
    print(
        utc(args.start),
        utc(args.end),
        len(names),
        coverage.size,
        coverage.sum(),
        {s: int((~z).sum()) for s, z in zip(names, coverage.T) if not z.all()},
        flush=True,
    )


if __name__ == "__main__":
    main()
