from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv
import numpy as np
from holdout_eval import HOME, DB, CAL, PLAN, signals, sample_month, month_edges
from weekday_drivers import plan
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen


def replay(bounds):
    tag, m, raw = sample_month(bounds)
    targets, _ = signals(m.view, raw, DB)
    p = m.view.panel
    values = []
    profits = []
    for phase in range(48):
        start = m.initial + phase
        schedule = np.arange(start, len(p.time), 48)
        weak = (p.time[schedule] // 86400 + 3) % 7 == CAL[tag]["skip"]
        weak[0] = False
        group = []
        for i, target in enumerate(targets):
            skip = weak if i else np.zeros(len(schedule), bool)
            net, details = plan(m, start, target, skip)
            group.append(details)
            profits.append((tag, phase, i, net.sum()))
        for a, b in PLAN["changes"]:
            increment = group[a] - group[b]
            active = increment[:, :, :4].sum(0)
            assert abs(active[:, 0].sum() - sum(group[a][:, :, 0].sum(1) - group[b][:, :, 0].sum(1))) < 1.0e-6
            for j, name in enumerate(p.symbols):
                if np.any(abs(active[j]) > 1.0e-8):
                    values.append([tag, phase, a, b, name, *active[j]])
    return profits, values


def main():
    spec = read(HOME / "before-outcomes.json")
    assert all(digest(HOME.parents[1] / k) == d for k, d in spec["code"].items())
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        cases = list(pool.map(replay, month_edges(PLAN["start"], PLAN["end"])))
    reference = sum([v[0] for v in cases], [])
    with (HOME / "outcomes.csv").open(encoding="utf-8-sig") as f:
        earlier = {
            (r[0], int(r[1]), int(r[2])): float(r[10]) for r in list(csv.reader(f))[1:] if r[4] == "常规"
        }
    assert len(reference) == len(earlier) == 2304
    for m, k, i, y in reference:
        assert abs(y - earlier[m, k, i]) < 1.0e-6
    data = sum([v[1] for v in cases], [])
    write_csv(
        HOME / "contributions.csv",
        ["月份", "起点", "候选", "基线", "合约", "增量", "价格", "资金费", "交易成本"],
        data,
    )
    monthly = []
    for t in range(1, 13):
        m = f"2022-{t:02}"
        for a, b in PLAN["changes"]:
            contributions = np.array([r[5:] for r in data if r[0] == m and r[2:4] == [a, b]]).reshape(-1, 4)
            expected = sum(earlier[m, x, a] - earlier[m, x, b] for x in range(48))
            assert abs(contributions[:, 0].sum() - expected) < 1.0e-5
            account = np.array([earlier[m, x, a] for x in range(48)])
            monthly.append([m, a, b, account.mean(), *(contributions.sum(0) / 48)])
    write_csv(
        HOME / "monthly-effect.csv",
        ["月份", "候选", "对照", "平均净收益", "增量", "价格", "资金费", "交易成本"],
        monthly,
    )
    frozen(
        HOME / "attribution.json",
        dict(
            count=len(reference),
            prior=digest(HOME / "outcomes.csv"),
            current=digest(HOME / "contributions.csv"),
            aggregate=digest(HOME / "monthly-effect.csv"),
        ),
    )
    print(len(reference), len(data), len(monthly))


if __name__ == "__main__":
    main()
