from __future__ import annotations

from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
import pandas as pd


COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
)


@dataclass(frozen=True)
class MinuteTrades:
    opening: int
    bars: np.ndarray
    quantity: np.ndarray
    value: np.ndarray

    @property
    def stop(self):
        return self.opening + len(self.bars) * 60


def read_minutes(path, first, stop):
    if first % 60 or stop % 60 or not first < stop <= first + 31 * 86400:
        raise ValueError("分钟行情区间不正确")
    with ZipFile(path) as archive:
        files = [v for v in archive.infolist() if v.filename.endswith(".csv")]
        if len(files) != 1 or files[0].file_size > 24000000:
            raise ValueError("分钟行情文件数量或体积异常")
        with archive.open(files[0]) as file:
            df = pd.read_csv(file, usecols=COLUMNS)
    if df.empty or not df.open_time.is_monotonic_increasing or df.open_time.duplicated().any():
        raise ValueError("分钟行情顺序不正确")
    section = df[(df.open_time >= first * 1000) & (df.open_time < stop * 1000)]
    times = section.open_time.to_numpy()
    if not np.array_equal(times, np.arange(first, stop, 60, dtype=np.int64) * 1000):
        raise ValueError("分钟行情缺少记录")
    if not np.array_equal(section.close_time.to_numpy(), times + 59999):
        raise ValueError("分钟结束时间不一致")
    bars = section[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if (
        not np.isfinite(bars).all()
        or (bars <= 0).any()
        or not np.array_equal(bars.min(1), bars[:, 2])
        or not np.array_equal(bars.max(1), bars[:, 1])
    ):
        raise ValueError("分钟开高低收数据无效")
    total = section[["volume", "quote_volume"]].to_numpy(dtype=float)
    buy = section[["taker_buy_volume", "taker_buy_quote_volume"]].to_numpy(dtype=float)
    if not (np.isfinite(total).all() and np.isfinite(buy).all()) or (buy < 0).any() or (total < buy).any():
        raise ValueError("主动成交量或成交额无效")
    qty, value = np.moveaxis(np.stack([total - buy, buy], axis=1), 2, 0)
    tolerance = np.maximum(1e-7, total[:, 1:2] * 1e-12)
    if (
        np.any(value < qty * bars[:, 2:3] - tolerance)
        or np.any(value > qty * bars[:, 1:2] + tolerance)
        or np.any((qty > 0) & (value <= 0))
    ):
        raise ValueError("成交额与分钟高低价不符")
    return MinuteTrades(first, bars, qty, value)


def check_hours(data, times, opening, closing, volume, taker):
    if (
        data.opening % 3600
        or data.stop % 3600
        or not np.array_equal(times, np.arange(data.opening, data.stop, 3600))
    ):
        raise ValueError("小时与分钟覆盖范围不一致")
    n = len(times)
    expected = np.column_stack([opening, closing, volume, taker])
    if expected.shape != (n, 4) or not np.isfinite(expected).all():
        raise ValueError("参照小时行情缺失")
    observed = np.column_stack(
        [
            data.bars[::60, 0],
            data.bars[59::60, 3],
            data.quantity.sum(1).reshape(n, 60).sum(1),
            data.quantity[:, 1].reshape(n, 60).sum(1),
        ]
    )
    return np.abs(observed - expected)
