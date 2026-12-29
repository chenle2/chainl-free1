from __future__ import annotations

from .feedback import require


def spans(start_year, month, count, alternative):
    require(month >= 0 and count > 0 and month + count <= 48 and alternative in (0, 1), "启动窗口超出档案")
    at = month
    while at < month + count:
        y, m = divmod(at, 12)
        end = min(12, m + month + count - at)
        yield (start_year + y, alternative if y == 3 else 0), m, end
        at += end - m


def acceptance(full, starts, expected, minimum):
    require(len(starts) == expected, "滚动起点不完整")
    series = sorted(starts)
    med = (series[(expected - 1) // 2] + series[expected // 2]) / 2
    wins = sum(x > 1e-7 for x in series)
    tests = [
        min(r["delta"] for r in full) > 0,
        min(r["trimmed"] for r in full) > 0,
        max(r["draw"] for r in full) <= 1e-7,
        max(r["risk"] for r in full) <= 1e-7,
        med > 0,
        wins >= minimum,
    ]
    return [wins, med, series[0], series[-1], *[int(t) for t in tests], int(all(tests))]
