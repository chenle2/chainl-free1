from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sim.basket import timestamp, utc
from sim.rate_audit import write_csv

P = Path("evaluations/settled/factor-study")
SOURCE = P.parent / "carry-share/fresh-aligned/paths.npz"
TZ = 10800
UPPER = timestamp("2026-12-25")
HISTORY = (
    ("2022年起", "2022-01-01"),
    ("2025年起", "2025-01-01"),
    ("2026年起", "2026-01-01"),
    ("最近85天", "2026-10-01"),
)


def sequence():
    manifest = json.loads(Path("evaluations/live/aligned/evidence/d26-15/trial.json").read_text())
    assert manifest["start"] % 86400 == TZ
    with np.load(SOURCE, allow_pickle=False) as data:
        assert json.loads(str(data["versions"])) == manifest["versions"]
        groups = data["groups"].tolist()
        assert len(groups) == 29
        dates = data["time"]
        periods = data["hours"].tolist()
        before = data["net"][:, :, :, periods.index(12)]
        after = data["net"][:, :, :, periods.index(23)]
    use = dates + 23 * 3600 <= UPPER
    assert np.all(np.diff(dates) == 86400) and (dates % 86400 == TZ).all()
    assert np.isfinite(before[use]).all() and np.isfinite(after[use]).all()
    return groups, dates[use], before[use], (after[use] - before[use]) / 11


def interval(path, mask):
    size = len(path)
    rng = np.random.default_rng(56123)
    samples = []
    for batch in range(12):
        anchor = rng.integers(0, size, (250, (size + 6) // 7))
        locations = ((anchor[:, :, None] + np.arange(7)) % size).reshape(250, -1)[:, :size]
        matched = mask[locations]
        counts = matched.sum(1)
        values = (path[locations] * matched).sum(1)
        samples.extend((values[counts > 0] / counts[counts > 0]).tolist())
    return np.quantile(samples, (0.025, 0.975))


def stats():
    groups, dates, prev, following = sequence()
    normal = prev[:, :, 0]
    best = normal.max(1)
    wins = np.isclose(normal, best[:, None], rtol=1.0e-11, atol=1.0e-7)
    tied = wins.sum(1)
    target = groups.index("ridge-short")
    benchmark = groups.index("equal-short")
    rival = groups.index("growth-short")
    selected = (following * wins[:, :, None]).sum(1) / tied[:, None]
    later_top = np.isclose(
        following[:, :, 0], following[:, :, 0].max(axis=1)[:, None], atol=1.0e-7, rtol=1.0e-11
    )
    retain = (later_top & wins).sum(1) / tied
    all_starts = np.ones(len(dates), dtype=bool)
    tests = [
        ("当时领先者继续持有", all_starts, best, selected, retain),
        ("岭回归空头全部样本", all_starts, normal[:, target], following[:, target], later_top[:, target]),
        (
            "岭回归空头领先或并列",
            wins[:, target],
            normal[:, target],
            following[:, target],
            later_top[:, target],
        ),
        (
            "岭回归空头领先且前12小时盈利",
            wins[:, target] & (best > 0),
            normal[:, target],
            following[:, target],
            later_top[:, target],
        ),
        (
            "两种岭回归空头位居前二",
            (np.minimum(normal[:, target], normal[:, rival]) >= np.sort(normal, axis=1)[:, -2] - 1.0e-7),
            normal[:, target],
            following[:, target],
            later_top[:, target],
        ),
    ]
    summary = []
    details = []
    for name, mask, previous, result, lead in tests:
        for suffix, start in HISTORY:
            window = dates >= timestamp(start)
            use = window & mask
            if use.sum() < 1:
                continue
            values = result[use, 0]
            edge = values - following[use, benchmark, 0]
            lower, upper = interval(result[window, 0], mask[window])
            growth = values.mean()
            summary.append(
                [
                    name,
                    suffix,
                    int(window.sum()),
                    len(values),
                    float(previous[use].mean()) / 12,
                    int((values > 0).sum()),
                    growth,
                    np.median(values),
                    np.quantile(values, 0.1),
                    np.quantile(values, 0.9),
                    lower,
                    upper,
                    np.mean(result[use, 1]),
                    np.mean(result[use, 2]),
                    edge.mean(),
                    int((edge > 1.0e-8).sum()),
                    lead[use].mean(),
                    (values.sum() - values.max()) / len(values),
                ]
            )
        if name != "岭回归空头领先或并列":
            continue
        for i in np.flatnonzero(mask):
            details.append(
                [
                    utc(dates[i]),
                    utc(dates[i] + 12 * 3600),
                    utc(dates[i] + 23 * 3600),
                    tied[i],
                    normal[i, target],
                    following[i, target, 0] * 11,
                    following[i, benchmark, 0] * 11,
                    following[i, target, 0],
                    following[i, target, 1],
                    following[i, target, 2],
                    bool(later_top[i, target]),
                ]
            )
    write_csv(
        P / "leader-next-hours.csv",
        [
            "前12小时筛选条件",
            "区间",
            "全部起点数",
            "满足条件数",
            "前12小时平均每小时",
            "后11小时累计净盈利次数",
            "后11小时每小时收益均值",
            "后11小时每小时收益中位数",
            "第10百分位",
            "第90百分位",
            "7天区块重采样下限",
            "7天区块重采样上限",
            "同一批提高成本后的时均净收益",
            "同一批信号延迟后时均净收益",
            "对等权空头时均增益",
            "胜过等权空头次数",
            "后11小时仍居首比例",
            "最好一期归零每小时",
        ],
        summary,
    )
    write_csv(
        P / "ridge-lead-dates.csv",
        [
            "起始 UTC",
            "第12小时 UTC",
            "第23小时 UTC",
            "领先并列数",
            "前12小时净收益",
            "后11小时净收益",
            "后11小时等权空头收益",
            "后11小时每小时收益",
            "高成本下每小时",
            "信号延迟后每小时",
            "后11小时仍居首",
        ],
        details,
    )
    print("source", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    for r in summary:
        if r[0] in ("当时领先者继续持有", "岭回归空头领先或并列", "两种岭回归空头位居前二") and r[1] in (
            "2022年起",
            "2026年起",
            "最近85天",
        ):
            print(r[0], r[1], r[2], r[3], r[5], *[round(r[i], 4) for i in (6, 7, 10, 11, 14, 16, 17)])


if __name__ == "__main__":
    stats()
