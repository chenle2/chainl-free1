from __future__ import annotations
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from microstructure.individual import inspect_day
from minute_table import (
    month_table,
    load_universe,
    POOLS,
    utc,
    timestamp,
    read,
    OUT,
    DATA,
    write_csv,
    frozen,
    digest,
)
from individual_store import INDIVIDUAL
from conflicting_archives import to_hourly, equal
from zipfile import ZipFile
import pandas as pd
from minute_store import paths
from collections import Counter

AUDIT = DATA / "tape-review"


def compare(pair):
    s, day = pair
    t = timestamp(day)
    year = int(day[:4])
    file = INDIVIDUAL / f"{s}-trades-{day}.zip"
    meta = read(OUT / "trade-receipts.json")[file.name]
    assert digest(file) == meta["sha256"]
    p = load_universe(POOLS[year], [s], t - 3600, t + 86400).panel
    try:
        trade = inspect_day(file, int(t), p.close[0, 0], 160000)
    except ValueError as e:
        print("拒绝", s, day, str(e), flush=True)
        return None
    rel = month_table(day[:7]).markets[s]
    i = (t - rel.opening) // 60
    orig = to_hourly(rel, i)
    raw = to_hourly(trade.minutes, 0)
    anchor = np.column_stack([v[1:, 0] for v in (p.open, p.high, p.low, p.close, p.volume, p.buy)])
    series = np.column_stack([val[i : i + 1440] for val in (rel.bars, rel.quantity, rel.value)])
    daily = np.column_stack([trade.minutes.bars, trade.minutes.quantity, trade.minutes.value])
    assert daily.shape == series.shape == (1440, 8)
    target = AUDIT / f"{day}-{s}.npy"
    if not target.exists():
        with target.with_suffix(".part").open("wb") as stream:
            np.save(stream, daily, allow_pickle=False)
        target.with_suffix(".part").replace(target)
    else:
        assert np.array_equal(np.load(target, allow_pickle=False), daily)
    if day.startswith("2026-12"):
        a = t
    else:
        a = timestamp(day[:7] + "-01")
    minute_file = paths((s, a, a + 86400 if day.startswith("2026-12") else a + 30 * 86400))[0]
    with ZipFile(minute_file) as z, z.open(z.namelist()[0]) as frame:
        times = pd.read_csv(frame, usecols=["open_time", "count"])
    stamp = (times.open_time.to_numpy() // 1000 - t) // 60
    eligible = (stamp >= 0) & (stamp < 1440)
    assert np.array_equal(stamp[eligible], np.arange(1440))
    cases = times["count"].to_numpy()[eligible]
    counts = cases == trade.counts
    same_price = equal(series[:, :4], daily[:, :4])
    same_qty = equal(series[:, 4:6], daily[:, 4:6])
    same_value = equal(series[:, 6:8], daily[:, 6:8])
    same_minute = same_price & same_qty & same_value & counts
    hours = equal(anchor, raw)
    minute = equal(orig, raw)
    bad = ~(hours & minute & same_minute.reshape(24, 60).all(1))
    missing = np.zeros(24, dtype=int)
    for lo, hi, start, stop in trade.missing:
        first = (start // 1000 - t) // 3600
        last = (stop // 1000 - t) // 3600
        missing[first : last + 1] += hi - lo - 1
    broken = np.zeros(24, dtype=int)
    for r in trade.inconsistent:
        broken[(r[1] // 1000 - t) // 3600] += 1
    issues = []
    for k in np.flatnonzero(bad):
        idx = slice(k * 60, (k + 1) * 60)
        issues.append(
            [
                s,
                utc(t + int(k) * 3600),
                int(hours[k]),
                int(minute[k]),
                int(same_price[idx].sum()),
                int(same_qty[idx].sum()),
                int(same_value[idx].sum()),
                int(counts[idx].sum()),
                int(missing[k]),
                int(broken[k]),
                int(cases[idx].sum()),
                int(trade.counts[idx].sum()),
                *anchor[k],
                *orig[k],
                *raw[k],
            ]
        )
    count = int(trade.counts.sum())
    row = [
        s,
        day,
        count,
        trade.first_id,
        trade.last_id,
        trade.first_ms,
        trade.last_ms,
        len(trade.missing),
        int(trade.last_id - trade.first_id + 1 - count),
        len(trade.inconsistent),
        int(hours.sum()),
        int(minute.sum()),
        int(same_minute.sum()),
        int(np.sum(counts)),
        int(same_qty.sum()),
        int(same_price.sum()),
        int(same_value.sum()),
        digest(target),
        meta["sha256"],
    ]
    return row, issues, [[s, day, *r] for r in trade.missing], [[s, day, *r] for r in trade.inconsistent]


def main():
    AUDIT.mkdir(exist_ok=True)
    allpairs = read(OUT / "trade-plan.json")["items"]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executor:
        results = []
        for i, r in enumerate(executor.map(compare, allpairs)):
            if r:
                results.append(r)
            if i % 10 == 9:
                print(i + 1, len(results), sum(u[0][2] for u in results), flush=True)
    stats = [r[0] for r in results]
    issues, gaps, errors = [sum([r[k] for r in results], []) for k in [1, 2, 3]]
    headers = ["合约", "日期"]
    write_csv(
        OUT / "trades-by-day.csv",
        headers
        + [
            "逐笔数",
            "首编号",
            "末编号",
            "首笔时间",
            "末笔时间",
            "跳号次数",
            "跳号数",
            "成交额异常",
            "符合小时",
            "符合分钟汇总",
            "分钟全符合",
            "笔数一致",
            "数量一致",
            "价位一致",
            "金额一致",
            "重建摘要",
            "来源摘要",
        ],
        stats,
    )
    write_csv(
        OUT / "trades-by-hour.csv",
        [
            "合约",
            "小时",
            "小时一致",
            "分钟汇总一致",
            "价位符合",
            "数量符合",
            "金额符合",
            "笔数符合",
            "跳号数",
            "成交额异常",
            "分钟笔数",
            "逐笔数",
            *(p + k for p in ["原小时", "月分钟", "逐笔"] for k in ["开", "高", "低", "收", "数量", "买量"]),
        ],
        issues,
    )
    write_csv(OUT / "trades-sequence.csv", headers + ["首编号", "末编号", "开始", "结束"], gaps)
    write_csv(
        OUT / "trades-invalid.csv",
        headers + ["编号", "时间", "价格", "数量", "标注成交额", "买方挂单"],
        errors,
    )
    print("统计", len(stats), len(issues), len(gaps), len(errors), flush=True)
    assert len(results) == len(allpairs)
    frozen(
        OUT / "trades-by-day.json",
        dict(
            criteria=digest(OUT / "trade-plan.json"),
            source=digest(OUT / "trade-receipts.json"),
            files={
                name: digest(OUT / (name + ".csv"))
                for name in ["trades-by-day", "trades-by-hour", "trades-sequence", "trades-invalid"]
            },
            observations=sum(r[2] for r in stats),
        ),
    )


if __name__ == "__main__":
    main()
