from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .feedback import require
from .monthly_entry import shift, trailing


@dataclass(frozen=True)
class Movement:
    relative: np.ndarray
    own: np.ndarray
    opening: np.ndarray
    thin: np.ndarray
    ready: np.ndarray

    def blocked(self, direction, threshold, rule):
        require(direction.shape == self.relative.shape and threshold > 0, "方向或门槛不匹配")
        signed = np.sign(direction) * self.relative
        outside = abs(signed) >= threshold
        if rule == 1:
            selected = self.thin & outside
        elif rule == 2:
            selected = self.thin & (signed >= threshold)
        elif rule == 3:
            selected = self.thin & (signed <= -threshold)
        elif rule == 4:
            selected = outside
        elif rule == 5:
            selected = self.thin
        elif rule == 6:
            selected = self.thin & (abs(self.own) >= threshold)
        elif rule == 7:
            selected = self.thin & ~outside
        elif rule == 8:
            selected = self.thin & outside & (self.relative * self.opening < 0)
        else:
            raise ValueError("无效方案")
        return selected & self.ready & (direction != 0)


def observe(closes, opening, days, spot, window, coverage):
    require(closes.ndim == 2 and closes.shape == opening.shape == days.shape == spot.shape, "行情矩阵错位")
    require(window > 0 and 1 <= coverage <= window, "观察条件异常")
    prior = shift(np.log(np.where(closes > 0, closes, np.nan)), 1)
    changes = prior - shift(prior, 1)
    middle = np.ma.median(np.ma.masked_invalid(changes), axis=1).filled(np.nan)[:, None]
    sigma = np.sqrt(trailing(changes * changes, window) / window)
    early = np.log(np.where(opening > 0, opening, np.nan)) - prior
    ready = (
        (np.isfinite(changes).sum(axis=1, keepdims=True) >= min(16, closes.shape[1]))
        & (sigma > 1e-10)
        & np.isfinite(sigma)
        & np.isfinite(early)
    )
    divisor = np.where(ready, sigma, 1.0)
    return Movement(
        (changes - middle) / divisor, changes / divisor, early, (days < coverage) & (spot < coverage), ready
    )


def combine_months(parts):
    require(bool(parts), "缺少月度行情")
    return Movement(
        *(
            np.concatenate([getattr(x, n) for x in parts])
            for n in ("relative", "own", "opening", "thin", "ready")
        )
    )
