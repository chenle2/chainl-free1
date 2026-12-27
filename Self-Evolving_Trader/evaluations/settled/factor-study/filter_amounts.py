from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from record_2022 import HOME, day_path
from checking_tape_2022 import FIELDS, settings


def evaluate(row):
    s, day, key, needed, reference = row
    file = day_path(s, day, "trades")
    assert digest(file) == key
    n = bad = 0
    lower = upper = total = 0.0
    multiples = [0] * 8
    off = []
    with pd.read_csv(file, **settings(file, FIELDS), chunksize=225000) as batches:
        for data in batches:
            estimated = data.price.to_numpy(dtype=float) * data.qty.to_numpy(dtype=float)
            amount = data.quote_qty.to_numpy(dtype=float)
            differences = ~np.isclose(estimated, amount, rtol=1.0e-10, atol=1.1e-8)
            gap = estimated[differences] - amount[differences]
            reported = amount[differences]
            n += len(data)
            bad += len(gap)
            if not len(gap):
                continue
            lower = min(lower, float(gap.min()))
            upper = max(upper, float(gap.max()))
            total += float(gap.sum())
            matched = np.zeros(len(gap), bool)
            for i in range(8):
                amount_per_tick = 10.0 ** (-i)
                mark = reported / amount_per_tick
                satisfies = (
                    (np.abs(mark - np.rint(mark)) < 1.0e-5)
                    & (gap >= -1.0e-8)
                    & (gap <= amount_per_tick + 1.0e-8)
                )
                multiples[i] += int(satisfies.sum())
                matched |= satisfies
            if not matched.all():
                ix = np.flatnonzero(differences)[np.flatnonzero(~matched)]
                if len(off) < 4:
                    off.extend(
                        data.loc[data.index[ix[:3]], ["id", "qty", "price", "quote_qty"]].values.tolist()
                    )
    assert n == needed and bad == reference, (s, day, n, bad, needed, reference)
    if off:
        print("复核", s, day, lower, upper, off[:1], flush=True)
    return [s, day, n, bad, lower, upper, total, *multiples, bad - max(multiples)]


def check(n):
    assert 1 <= n <= 4
    source = read(HOME / "examined.json")
    assert source["evidence"]["matched.csv"] == digest(HOME / "matched.csv")
    names = pd.read_csv(HOME / "matched.csv").set_index(["合约", "日期"])
    receipts = read(HOME / "trades-evidence.json")["records"]
    tasks = []
    for s, d, m, _ in receipts:
        row = names.loc[s, d]
        if row.预热异常:
            tasks.append((s, d, m["sha"], int(row.逐笔计数), int(row.预热异常)))
    print(len(tasks), flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as workers:
        checked = list(workers.map(evaluate, tasks))
    f = HOME / "quote-rounding.csv"
    write_csv(
        f,
        [
            "合约",
            "日期",
            "交易数",
            "差异数",
            "最小差",
            "最大差",
            "差额合计",
            *(f"吻合{i}位" for i in range(8)),
            "单一精度未解释",
        ],
        checked,
    )
    assert sum(v[3] for v in checked) == int(names.预热异常.sum())
    numbers = dict(
        reported=int(names.逐笔计数.sum()),
        checked=sum(v[2] for v in checked),
        affected=sum(v[3] for v in checked),
        unresolved=sum(v[-1] for v in checked),
        low=min(v[4] for v in checked),
        high=max(v[5] for v in checked),
    )
    frozen(
        HOME / "quote-rounding.json",
        dict(
            source=digest(HOME / "examined.json"),
            script=digest(Path(__file__)),
            csv=digest(f),
            summary=numbers,
        ),
    )
    print(numbers)


if __name__ == "__main__":
    check(int(sys.argv[1]))
