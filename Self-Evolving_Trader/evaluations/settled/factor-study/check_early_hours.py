from __future__ import annotations
import time, httpx, os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc, timestamp
from sim.group_ledger import read, frozen
from microstructure.transactions import request_archive
from minute_table import OUT, DATA, POOLS, load_universe
from minute_store import active, verify, address, key, paths
from conflicting_archives import equal

FOUR = DATA / "evidence-23"
PLAN = OUT / "check-2023.json"
EXPECTED = "f2f6de9869be4a887bab4de23923060cadbc068cb07d87b00348feeb42c9264b"


def hour(t):
    symbol, first, end = t
    ref = load_universe(POOLS[2023], [symbol], first, end).panel
    parent = paths(t)[0]
    if not parent.exists():
        parent = FOUR / (key(t) + ".zip")
    frame = pd.read_csv(parent)
    data = frame[(frame.open_time >= first * 1000) & (frame.open_time < end * 1000)]
    assert np.array_equal(data.open_time.values, np.arange(first, end, 60) * 1000)
    assert np.array_equal(data.close_time.values, data.open_time.values + 59999)
    bars = data[["open", "high", "low", "close"]].to_numpy(dtype=float)
    qty = data[["volume", "quote_volume"]].to_numpy(dtype=float)
    bought = data[["taker_buy_volume", "taker_buy_quote_volume"]].to_numpy(dtype=float)
    sold = qty - bought
    assert np.all(np.isfinite(np.column_stack((bars, qty, bought))))
    valid = (bars.min(1) == bars[:, 2]) & (bars.max(1) == bars[:, 1]) & (bars.min(1) > 0)
    for q in (bought, sold):
        tolerance = np.maximum(1e-7, qty[:, 1] * 1e-12)
        valid &= (
            (q.min(1) >= 0)
            & (q[:, 1] >= q[:, 0] * bars[:, 2] - tolerance)
            & (q[:, 1] <= q[:, 0] * bars[:, 1] + tolerance)
            & ((q[:, 0] == 0) | (q[:, 1] > 0))
        )
    problems = [
        [symbol, utc(first + int(i) * 60), *bars[i], *qty[i], *bought[i]] for i in np.flatnonzero(~valid)
    ]
    h = bars.reshape(-1, 60, 4)
    hours = np.column_stack(
        [
            h[:, 0, 0],
            h[:, :, 1].max(1),
            h[:, :, 2].min(1),
            h[:, -1, 3],
            qty[:, 0].reshape(-1, 60).sum(1),
            bought[:, 0].reshape(-1, 60).sum(1),
        ]
    )
    old = np.column_stack([x[:, 0] for x in (ref.open, ref.high, ref.low, ref.close, ref.volume, ref.buy)])
    failures = ~equal(hours, old) | ~valid.reshape(-1, 60).all(1)
    different = [[symbol, utc(first + int(i) * 3600), *old[i], *hours[i]] for i in np.flatnonzero(failures)]
    return (
        problems,
        different,
        [symbol, utc(first)[:7], len(bars), len(failures), len(problems), len(different)],
    )


def main():
    assert digest(PLAN) == EXPECTED
    FOUR.mkdir(exist_ok=True)
    tasks = list(active(2023))
    allreceipts = {}
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=35.0, trust_env=False) as c:
        for job in tasks:
            if paths(job)[1].exists():
                meta = verify(job)
            else:
                dest = FOUR / (key(job) + ".zip")
                if not dest.exists():
                    sha = request_archive(c, address(job), dest)
                    frozen(dest.with_suffix(".json"), dict(url=address(job), sha256=sha))
                    time.sleep(0.35)
                meta = read(dest.with_suffix(".json"))
                assert digest(dest) == meta["sha256"] and meta["url"] == address(job)
            allreceipts[key(job)] = meta
    frozen(OUT / "archived-2023.json", allreceipts)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(hour, tasks))
    problems, different = [sum([x[i] for x in result], []) for i in (0, 1)]
    checks = [r[2] for r in result]
    print(len(checks), len(problems), len(different), sorted(set(r[1][:10] for r in different))[:35])
    write_csv(
        OUT / "invalid-2023.csv",
        ["合约", "时间", "开", "高", "低", "收", "数量", "成交额", "主动买量", "主动买额"],
        problems,
    )
    write_csv(
        OUT / "suspicious-2023.csv",
        [
            "合约",
            "时间",
            *(a + b for a in ["小时", "分钟"] for b in ["开", "高", "低", "收", "数量", "主动买量"]),
        ],
        different,
    )
    write_csv(OUT / "integrity-2023.csv", ["合约", "月份", "分钟", "小时", "异常分钟", "差异小时"], checks)


if __name__ == "__main__":
    main()
