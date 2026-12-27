from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from weekday_check import sample_month, FEES, utc, timestamp, month_edges
from weekday_protection import execute
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from assemble import ROOT

HOME = ROOT / "iteration/validation-2022"


def prior(pair):
    month, market, raw = sample_month(pair)
    n = (pair[1] - pair[0]) // 3600
    merged = np.empty((48, 3, n))
    for phase in range(48):
        start = market.initial + phase
        for j, lag in enumerate((1, 1, 2)):
            scores, returns, log = execute(
                market, raw, start, lag, np.arange(n - phase) % 48 == 0, 10000.0, FEES[j], 10000.0
            )
            if scores[6] >= 0:
                raise ValueError(f"{month} 参考净值耗尽")
            merged[phase, j] = returns
    print(month, len(merged), flush=True)
    return market.view.panel.time[market.initial :], merged


def main():
    spec = read(HOME / "criteria.json")
    assert all(digest(ROOT / k) == v for k, v in spec["sources"].items())
    jobs = month_edges(timestamp("2021-01-01"), timestamp("2022-12-01"))
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        samples = list(pool.map(prior, jobs))
    table = {}
    for i in range(12):
        t, vals = zip(*samples[i : i + 12])
        calendar = np.concatenate(t)[:-24]
        matrix = np.concatenate(vals, axis=2)[:, :, :-24]
        next_time = int(calendar[-1] + 25 * 3600)
        assert np.all(np.diff(calendar) == 3600) and utc(next_time).startswith("2022-")
        result = np.einsum("pdh,d->ph", matrix, [0.6, 0.2, 0.2]).mean(0)
        weeks = (calendar // 86400 + 3) % 7
        rates = [float(np.mean(result[weeks == j])) for j in range(7)]
        key = utc(next_time)[:7]
        table[key] = dict(
            start=next_time,
            begin=int(calendar[0]),
            through=int(calendar[-1]) + 3600,
            averages=rates,
            skip=int(np.argmin(rates)),
        )
    assert len(table) == 12
    frozen(HOME / "calendar.json", table)
    print("verified", len(table), digest(HOME / "calendar.json"))


if __name__ == "__main__":
    main()
