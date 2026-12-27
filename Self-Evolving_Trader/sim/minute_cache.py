from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .basket import load_panel, timestamp, utc
from .continuation import attainable_prices


def fill_cache(root, origin, stop, path):
    panel = load_panel(root, "1h", origin, stop, required_funding=False)
    shape = panel.time.size, len(panel.symbols)
    output = {name: np.empty(shape) for name in ("hi", "lo", "minute", "late", "traded", "wide")}
    for i in range(0, len(panel.time), 24 * 7):
        end = min(i + 24 * 7, len(panel.time))
        a, b = int(panel.time[i]), int(panel.time[end - 1]) + 3600
        minute = load_panel(root, "1m", a, b, required_funding=False)
        piece = panel.cut(a, b)
        if not np.allclose(minute.close[59::60], piece.close, rtol=1.0e-8):
            raise ValueError("小时和分钟收盘价不一致 " + utc(a))
        top, bottom = attainable_prices(minute, piece, 500.0)
        output["hi"][i:end] = top
        output["lo"][i:end] = bottom
        output["minute"][i:end] = minute.open[1::60]
        output["late"][i:end] = minute.open[3::60]
        tick = minute.open.reshape(end - i, 60, -1)[:, 1:5]
        vol = minute.volume.reshape(end - i, 60, -1)[:, 1:5]
        available = vol * tick >= 500.0
        chosen = np.argmax(available, axis=1)
        first = np.take_along_axis(tick, chosen[:, None, :], axis=1)[:, 0]
        output["traded"][i:end] = np.where(available.any(axis=1), first, np.nan)
        output["wide"][i:end] = minute.open[5::60]
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, time=panel.time, symbols=np.asarray(panel.symbols), **output)
    temp.replace(path)
    print("coverage", origin, stop, shape, "illiquid", np.isnan(output["traded"]).sum(), flush=True)


def load(path, panel):
    with np.load(path, allow_pickle=False) as cache:
        t = cache["time"]
        first = int(t.searchsorted(panel.time[0]))
        sl = slice(first, first + len(panel.time))
        if tuple(cache["symbols"]) != panel.symbols or not np.array_equal(t[sl], panel.time):
            raise ValueError("行情区间或币种顺序不一致")
        return {k: cache[k][sl] for k in cache.files if k not in ("time", "symbols")}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    fill_cache(args.state, args.start, args.end, args.output)


if __name__ == "__main__":
    main()
