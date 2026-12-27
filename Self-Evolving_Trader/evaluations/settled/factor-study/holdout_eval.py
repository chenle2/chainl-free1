from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
import sqlite3
import numpy as np

from holdout_calendar import HOME, ROOT, sample_month, execute, FEES, month_edges, read, frozen, digest
from assemble import POOLS
from microstructure.positioning import jobs
from sim.position_signals import load
from sim.signals import ema, changes, volatility
from sim.adaptive import normalized
from sim.net_rate import weights
from sim.basket import utc
from sim.rate_audit import write_csv
from weekday_check import LABELS, FOLDER
from participants import relative
from deferral import shift

DB = HOME / "positioning.sqlite3"
PLAN = read(HOME / "criteria.json")
CAL = read(HOME / "calendar.json")
LIMIT = PLAN["limit"]


def verify():
    assert (
        digest(HOME / "criteria.json") == "0c2f67bd5d9ce6f5fb914f7ae43cdd24bab48372e42066ea1a1644c6dd32f7eb"
    )
    assert (
        digest(HOME / "calendar.json") == "337fabe485a674de429cf4d465774989ae3c0ddd44c81ba3acf0da82b7adb240"
    )
    assert all(digest(ROOT / k) == v for k, v in PLAN["sources"].items())
    assert [[c.spread, c.slippage, c.commission] for c in FEES] == PLAN["costs"]
    want = set(jobs([POOLS[2022]], PLAN["start"], PLAN["end"], 1, 20))
    with closing(sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        have = list(db.execute("select symbol,day,digest,coverage,error from readings order by day,symbol"))
    assert {(r[0], r[1]) for r in have} == want
    assert all(r[2] or "404" in str(r[4]) for r in have)
    frozen(HOME / "inputs.json", [list(r) for r in have])
    return len(have), sum(bool(r[2]) for r in have)


def signals(view, original, database):
    p = view.panel
    assert len(p.symbols) == 20
    entries = load(database, p).entries
    spread = entries[:, :, 3] - entries[:, :, 4]
    count = (np.isfinite(spread) & view.live).sum(1)
    extra = 0.25 * relative(spread, view.live)
    assert not np.any(extra[count < 16]) and not np.any(extra[~np.isfinite(spread)])
    x = np.log(p.close)
    price = changes(x, 336) / (volatility(changes(x, 1), 144) * np.sqrt(336))
    funding = 0.35 * normalized(ema(-p.funding / p.open, 336))
    rank = price + funding
    np.testing.assert_array_equal(weights(rank, 1, "both", 2), original)
    return (
        original,
        original,
        weights(rank + extra, 1, "both", 2),
        weights(rank + np.where(price * funding < 0, 0.0, extra), 1, "both", 2),
    ), count


def one(bounds):
    month, market, original = sample_month(bounds)
    assert CAL[month]["start"] == bounds[0] and CAL[month]["through"] == bounds[0] - 86400
    rules, count = signals(market.view, original, DB)
    stamp = market.view.panel.time
    base = market.initial
    available = count[base - 2 : -2]
    coverage = [
        month,
        len(available),
        int(available.sum()),
        int((available >= 16).sum()),
        int(available.min()),
    ]
    with np.load(FOLDER / f"{month}.npz", allow_pickle=False) as old:
        control = old["summary"][:, :, 0]
    rows = []
    panel = np.empty((48, 3, 4, len(available) // 24))
    for i, target in enumerate(rules):
        for phase in range(48):
            first = base + phase
            ticks = np.arange(first, len(stamp), 48)
            skip = ((stamp[ticks] // 86400 + 3) % 7 == CAL[month]["skip"]) & (i != 0)
            skip[0] = False
            for j, lag in enumerate((PLAN["lag_hours"], PLAN["lag_hours"], PLAN["alternative_lag"])):
                pts = ticks - 1 - lag
                assert np.all(stamp[pts] + 3600 == stamp[ticks] - lag * 3600)
                changed = int(np.count_nonzero((abs(target[pts] - original[pts]).sum(1) > 1e-7) & ~skip))
                accepted = int(((count[pts] >= 16) & ~skip).sum())
                weights_, active = shift(target, first, lag, 48, skip, None)
                metrics, pnl, _ = execute(market, weights_, first, lag, active, LIMIT, FEES[j], LIMIT)
                if i == 0:
                    np.testing.assert_allclose(metrics, control[phase, j], rtol=0, atol=1.0e-6)
                assert len(pnl) == len(available) and np.isfinite(pnl).all()
                panel[phase, j, i] = pnl.reshape(-1, 24).sum(1)
                rows.append(
                    [
                        month,
                        phase,
                        i,
                        PLAN["names"][i],
                        LABELS[j],
                        len(pnl),
                        int(active.sum()),
                        int(skip.sum()),
                        accepted,
                        changed,
                        *metrics.tolist(),
                    ]
                )
    print(month, len(rows), flush=True)
    return rows, coverage, panel


def assess(panel, rows):
    profile = PLAN["acceptance"]
    size = profile["paired_blocks"]
    moon = np.array(
        [
            i
            for i, (a, b) in enumerate(month_edges(PLAN["start"], PLAN["end"]))
            for _ in range((b - a) // 86400)
        ]
    )
    assert len(moon) == 365 and panel.shape == (48, 3, 4, 365)
    gains = np.stack([panel[:, :, :, moon == m].sum(3) for m in range(12)], axis=3)
    hours = np.bincount(moon) * 24
    dd = np.empty_like(gains)
    failures = np.empty_like(gains)
    for r in rows:
        key = (r[1], LABELS.index(r[4]), r[2], int(r[0][-2:]) - 1)
        assert np.isclose(gains[key], r[10], atol=1e-7, rtol=0)
        dd[key], failures[key] = r[11], r[16]
    rng = np.random.default_rng(profile["seed"])
    draws = rng.integers(0, 12, (profile["replicates"], 12 // size))
    index = (draws[:, :, None] + np.arange(size)) % 12
    index = index.reshape(len(draws), 12)
    table = []
    for x, y in PLAN["changes"]:
        delta = gains[:, :, x] - gains[:, :, y]
        normal = delta[:, 0].mean(0)
        positive = normal[normal > 0]
        share = float(positive.max() / positive.sum()) if len(positive) else 1.0
        counts = int((normal > 0).sum())
        phases = int((delta[:, 0].sum(1) > 0).sum())
        increases = delta.sum(2).mean(0) / hours.sum()
        after = gains[:, :, x].sum(2).mean(0) / hours.sum()
        change = (dd[:, :, x].max((0, 2)) - dd[:, :, y].max((0, 2))).max()
        ruin = int((failures[:, :, x] >= 0).sum())
        distribution = normal[index].sum(1) / hours[index].sum(1)
        bottom, top = np.quantile(distribution, [0.025, 0.975])
        family = np.quantile(distribution, 0.025 / len(PLAN["changes"]))
        ok = (
            counts >= profile["min_months"]
            and phases / 48 >= profile["improve_fraction"]
            and change <= profile["max_drawdown_growth"]
            and not ruin
            and share <= profile["concentration"]
            and increases.min() > 0
            and after.min() > 0
            and bottom > profile["lower95"]
        )
        table.append(
            [
                x,
                y,
                *increases.tolist(),
                *after.tolist(),
                counts,
                phases,
                change,
                ruin,
                share,
                bottom,
                top,
                family,
                int(ok),
                int(ok and family > 0),
            ]
        )
    return table


def main():
    print("数据范围", verify(), flush=True)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        full = list(pool.map(one, month_edges(PLAN["start"], PLAN["end"])))
    rows = sum((v[0] for v in full), [])
    panel = np.concatenate([v[2] for v in full], 3)
    assert len(rows) == len({tuple(x[:5]) for x in rows}) == 6912
    result = assess(panel, rows)
    write_csv(
        HOME / "outcomes.csv",
        [
            "月份",
            "启动",
            "编号",
            "规则",
            "情景",
            "小时",
            "调仓",
            "跳过",
            "有效持仓因子",
            "变化",
            "净收益",
            "最大回撤",
            "成本",
            "资金费",
            "成交笔数",
            "名义持仓",
            "耗尽",
            "最低不利估值",
            "亏损",
            "盈利",
        ],
        rows,
    )
    write_csv(
        HOME / "coverage.csv",
        ["月份", "小时", "有效合约小时", "达标小时", "最少有效合约"],
        [v[1] for v in full],
    )
    write_csv(
        HOME / "comparisons.csv",
        [
            "候选",
            "对照",
            "常规增量",
            "加成本增量",
            "延迟增量",
            "常规收益",
            "加成本收益",
            "延迟收益",
            "改善月份",
            "改善启动",
            "最大回撤变化",
            "耗尽次数",
            "最高单月贡献",
            "区间下界",
            "区间上界",
            "四组校正下界",
            "达到标准",
            "校正后达到标准",
        ],
        result,
    )
    np.savez_compressed(HOME / "daily.npz", profit=panel)
    print("完成", len(rows), len(result))


if __name__ == "__main__":
    main()
