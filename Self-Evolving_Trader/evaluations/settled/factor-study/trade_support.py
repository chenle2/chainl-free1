from __future__ import annotations
import csv, os, httpx
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from conflicting_archives import equal, collect, to_hourly
from minute_table import (
    DATA,
    OUT,
    POOLS,
    read,
    frozen,
    load_universe,
    digest,
    month_table,
    write_csv,
    utc,
    timestamp,
    read_minutes,
)
from individual_store import INDIVIDUAL
from inspect_individual import AUDIT
from microstructure.directional_volume import MinuteTrades


def check(task):
    row, orphan, invalid, extra = task
    (
        s,
        day,
        heat,
        no,
        group,
        bad,
        mid,
        left,
        right,
        known,
        cross,
        crosschecked,
        span,
        identity,
        jumps,
        broken,
        ungrouped,
    ) = row
    when = timestamp(day)
    assert bad == 0 and mid == 0 and right == 0 and cross == crosschecked
    path = AUDIT / f"{day}-{s}.npy"
    assert digest(path) == identity
    observed = np.load(path, allow_pickle=False)
    assert observed.shape == (1440, 8)
    if heat:
        daily = read_minutes(extra, when, when + 86400)
        original = np.column_stack([daily.bars, daily.quantity, daily.value])
    else:
        source = month_table(day[:7]).markets[s]
        first = (when - source.opening) // 60
        original = np.column_stack(
            [q[first : first + 1440] for q in (source.bars, source.quantity, source.value)]
        )
    match = equal(observed, original)
    ref = load_universe(POOLS[int(day[:4])], [s], when, when + 86400).panel
    old = np.column_stack([v[:, 0] for v in (ref.open, ref.high, ref.low, ref.close, ref.volume, ref.buy)])
    new = to_hourly(MinuteTrades(when, observed[:, :4], observed[:, 4:6], observed[:, 6:8]), 0)
    eq_1h = equal(old, new)
    different = np.flatnonzero(~match)
    changed_hours = np.flatnonzero(~eq_1h)
    ranges = sorted((int(r[2]), int(r[3])) for r in orphan if r[5] == 3)
    data = []
    qty = np.zeros((1440, 2))
    counter = np.zeros(1440, dtype=int)
    if ranges:
        keys = np.array(ranges, dtype=np.int64)
        assert np.all(keys[1:, 0] > keys[:-1, 1])
        file = INDIVIDUAL / f"{s}-trades-{day}.zip"
        with pd.read_csv(file, chunksize=220000) as chunks:
            for q in chunks:
                seq = q.id.values
                pos = keys[:, 0].searchsorted(seq, side="right") - 1
                mask = (pos >= 0) & (seq <= keys[pos, 1])
                if not mask.any():
                    continue
                sub = q.loc[mask]
                minute = (sub.time.to_numpy() // 1000 - when) // 60
                np.add.at(counter, minute, 1)
                np.add.at(qty, (minute, (~sub.is_buyer_maker.to_numpy()).astype(int)), sub.qty.to_numpy())
                for x in sub.itertuples(index=False):
                    k = (int(x.time) // 1000 - when) // 60
                    data.append(
                        [
                            s,
                            day,
                            int(x.id),
                            int(x.time),
                            float(x.price),
                            float(x.qty),
                            int(x.is_buyer_maker),
                            int(match[k]),
                            int(eq_1h[k // 60]),
                        ]
                    )
        assert abs(qty.sum() - sum(float(r[10]) for r in orphan if r[5] == 3)) < 1.0e-5 + 1.0e-10 * qty.sum()
    assert counter.sum() == ungrouped and no == known + left + ungrouped
    corrected_ids = {v[2] for v in data}
    issues = []
    for r in invalid:
        id_, ms, price, count, declared = r[2:7]
        k = (ms // 1000 - when) // 60
        m = round(np.log10(price * count / declared))
        assert m in (-4, 7) and np.isclose(price * count, declared * 10**m, rtol=1e-6, atol=1.0e-7)
        issues.append([s, day, id_, ms, m, int(id_ not in corrected_ids), int(match[k]), int(eq_1h[k // 60])])
    changed = [
        [
            s,
            utc(when + int(j) * 60),
            heat,
            int(eq_1h[j // 60]),
            counter[j],
            *qty[j],
            *original[j],
            *observed[j],
        ]
        for j in different
    ]
    hours = [
        [
            s,
            utc(when + int(h) * 3600),
            heat,
            int((~match)[60 * h : 60 * h + 60].sum()),
            int(counter[60 * h : 60 * h + 60].sum()),
            *old[h],
            *new[h],
        ]
        for h in changed_hours
    ]
    return data, issues, changed, hours


def gettable(path):
    return list(pd.read_csv(OUT / path).itertuples(index=False, name=None))


def main():
    id0 = read(OUT / "raw-full.json")
    assert all(h == digest(OUT / name) for name, h in id0["evidence"].items())
    allrows = gettable("raw-full-matched.csv")
    conflicts = gettable("raw-full-conflicts.csv")
    invalid = gettable("trades-invalid.csv")
    adjacent = gettable("raw-adjacent.csv")
    assert len(allrows) == 145
    assert sum(r[7] for r in allrows) == sum(r[2] for r in adjacent)
    jobs = []
    references = []
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=42.0) as c:
        for r in allrows:
            s, d = r[:2]
            if r[2]:
                path, checksum = collect(c, s, d, "1m")
                references.append([s, d, checksum])
            else:
                path = None
            jobs.append(
                (r, [x for x in conflicts if x[:2] == r[:2]], [x for x in invalid if x[:2] == r[:2]], path)
            )
    print("预热样本", len(references), flush=True)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        final = list(pool.map(check, jobs))
    orphans, issues, minutes, hours = [sum([r[k] for r in final], []) for k in range(4)]
    assert len(issues) == len(invalid)
    names = ["合约", "日期"]
    results = {}
    for key, headers, records in [
        ("remaining", names + ["编号", "时间", "价格", "数量", "买方挂单", "符合分钟", "符合小时"], orphans),
        ("amount", names + ["编号", "时间", "差额数量级", "有聚合记录", "符合分钟", "符合小时"], issues),
        (
            "minutes",
            [
                "合约",
                "时刻",
                "预热",
                "符合小时",
                "未归组笔数",
                "未归组主动卖",
                "未归组主动买",
                *(
                    x + y
                    for x in ["分钟", "逐笔"]
                    for y in ["开", "高", "低", "收", "卖量", "买量", "卖额", "买额"]
                ),
            ],
            minutes,
        ),
        (
            "hours",
            [
                "合约",
                "时刻",
                "预热",
                "分钟差异数",
                "未归组笔数",
                *(x + y for x in ["小时", "逐笔"] for y in ["开", "高", "低", "收", "量", "买量"]),
            ],
            hours,
        ),
    ]:
        name = f"support-{key}.csv"
        write_csv(OUT / name, headers, records)
        results[name] = digest(OUT / name)
        print(key, len(records), flush=True)
    neither = [r for r in orphans if not (r[7] or r[8])]
    print("未交叉核对", len(neither), len([r for r in issues if not any(r[-3:])]))
    frozen(
        OUT / "support.json",
        dict(
            raw=digest(OUT / "raw-full.json"),
            midnight=digest(OUT / "raw-adjacent.json"),
            warmup=references,
            table=results,
            unsupported=len(neither),
        ),
    )


if __name__ == "__main__":
    main()
