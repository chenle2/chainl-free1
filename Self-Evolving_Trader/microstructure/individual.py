from __future__ import annotations

from dataclasses import dataclass
from zipfile import ZipFile
import pandas as pd
import numpy as np

from .directional_volume import MinuteTrades

FIELDS = ("id", "price", "qty", "quote_qty", "time", "is_buyer_maker")


@dataclass(frozen=True)
class DayArchive:
    minutes: MinuteTrades
    counts: np.ndarray
    first_id: int
    last_id: int
    first_ms: int
    last_ms: int
    missing: tuple[tuple[int, int, int, int], ...]
    inconsistent: tuple[tuple[int, int, float, float, float, bool], ...]


def trade_day(file, first, previous_close, rows_per_chunk):
    report = inspect_day(file, first, previous_close, rows_per_chunk)
    if report.inconsistent:
        raise ValueError("逐笔成交额与价格乘数量不一致")
    if report.missing:
        raise ValueError("逐笔成交编号不连续")
    return report


def inspect_day(file, first, previous_close, rows_per_chunk):
    if type(first) is not int or first % 86400 or type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("逐笔档案交易日或分块长度无效")
    if not 0 < previous_close < np.inf:
        raise ValueError("缺少有效的上一个收盘价")
    count = np.zeros(1440, dtype=np.int64)
    bars = np.zeros((1440, 4))
    bars[:, 2] = np.inf
    size = np.zeros(2880)
    value = np.zeros(2880)
    first_id = last_id = first_ms = last_ms = -1
    gaps = []
    conflicts = []
    with ZipFile(file) as archive:
        files = archive.infolist()
        if len(files) != 1 or not files[0].filename.endswith(".csv") or files[0].file_size > 4000000000:
            raise ValueError("逐笔成交档案格式或体积异常")
        with archive.open(files[0]) as raw, pd.read_csv(raw, chunksize=rows_per_chunk) as chunks:
            for batch in chunks:
                if (
                    tuple(batch.columns) != FIELDS
                    or batch.isna().values.any()
                    or batch.is_buyer_maker.dtype != bool
                ):
                    raise ValueError("成交档案字段、空值或主动方向异常")
                if batch.empty:
                    continue
                seq = batch.id.to_numpy()
                ms = batch.time.to_numpy()
                if (
                    seq.dtype != np.int64
                    or ms.dtype != np.int64
                    or seq[0] < 0
                    or seq[0] <= last_id
                    or (np.diff(seq) <= 0).any()
                ):
                    raise ValueError("逐笔交易编号类型无效、重复或逆序")
                if (
                    ms[0] < max(last_ms, first * 1000)
                    or ms[-1] >= (first + 86400) * 1000
                    or (np.diff(ms) < 0).any()
                ):
                    raise ValueError("成交时间不在交易日内或顺序异常")
                px = batch.price.to_numpy(dtype=float)
                qty = batch.qty.to_numpy(dtype=float)
                amt = batch.quote_qty.to_numpy(dtype=float)
                amount = px * qty
                if any(not np.all(np.isfinite(v) & (v > 0)) for v in (px, qty, amt, amount)):
                    raise ValueError("成交额、成交价或成交量无效")
                maker = batch.is_buyer_maker.to_numpy()
                for j in np.flatnonzero(~np.isclose(amount, amt, rtol=1e-10, atol=1.1e-8)):
                    conflicts.append(
                        (int(seq[j]), int(ms[j]), float(px[j]), float(qty[j]), float(amt[j]), bool(maker[j]))
                    )
                if first_id < 0:
                    first_id, first_ms = int(seq[0]), int(ms[0])
                elif int(seq[0]) != last_id + 1:
                    gaps.append((last_id, int(seq[0]), last_ms, int(ms[0])))
                for j in np.flatnonzero(np.diff(seq) > 1):
                    gaps.append((int(seq[j]), int(seq[j + 1]), int(ms[j]), int(ms[j + 1])))
                last_id, last_ms = int(seq[-1]), int(ms[-1])
                minute = (ms - first * 1000) // 60000
                left = np.r_[0, np.flatnonzero(np.diff(minute)) + 1]
                right = np.r_[left[1:] - 1, len(ms) - 1]
                k = minute[left]
                new = count[k] == 0
                bars[k[new], 0] = px[left[new]]
                bars[k, 1] = np.maximum(bars[k, 1], np.maximum.reduceat(px, left))
                bars[k, 2] = np.minimum(bars[k, 2], np.minimum.reduceat(px, left))
                bars[k, 3] = px[right]
                count[k] += right - left + 1
                side = 2 * minute + (~maker).astype(np.int64)
                size += np.bincount(side, weights=qty, minlength=2880)
                value += np.bincount(side, weights=amount, minlength=2880)
    if first_id < 0 or count.sum() + sum(b - a - 1 for a, b, _, _ in gaps) != last_id - first_id + 1:
        raise ValueError("逐笔成交总数与编号区间不符")
    for j in np.flatnonzero(count == 0):
        bars[j] = previous_close if j == 0 else bars[j - 1, 3]
    frame = MinuteTrades(first, bars, size.reshape(-1, 2), value.reshape(-1, 2))
    return DayArchive(frame, count, first_id, last_id, first_ms, last_ms, tuple(gaps), tuple(conflicts))
