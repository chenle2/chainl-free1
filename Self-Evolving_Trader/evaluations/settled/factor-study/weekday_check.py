from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from sim.basket import timestamp, utc
from sim.net_rate import factors, signals
from sim.rate_fit import sample, month_edges
from sim.validate_accounts import TradingMonth
from sim.mark_risk import minute_path
from sim.engine import ExecutionCosts
from sim.group_ledger import read
from sim.rate_audit import write_csv
from iteration_study import POOLS, LOC, STUDY, MARKS
from schedule_profiles import execute
from deferral import shift

MODEL = read(LOC / "rate/model.json")
RULE = MODEL["spec"]["members"][0]
LABELS = ("常规", "加成本", "延迟信号")
FEES = (
    ExecutionCosts(**MODEL["scenario"]["costs"]),
    ExecutionCosts(10.0, 3.0, 5.0),
    ExecutionCosts(**MODEL["scenario"]["costs"]),
)
FOLDER = STUDY / "weekday"
SPAN = RULE["stride"]
assert SPAN == 48 and MODEL["threshold"] == 0.005 and "regressor" not in MODEL


def sample_month(bounds):
    a, b = bounds
    v, first = sample(POOLS[int(utc(a)[:4])], "20", a, b)
    stamp = utc(a)[:7]
    prices = signals(factors(v.panel), RULE)
    extra = {
        date: minute_path(path, v.panel, date, date + 86400) for date, path in MARKS.items() if a <= date < b
    }
    obj = TradingMonth(a, b, v, first, {"rate": MODEL}, {}, None, {}, {}, {}, extra)
    return stamp, obj, prices


def sweep(bounds):
    stamp, month, raw = sample_month(bounds)
    count = int((month.end - month.start) // 3600)
    positions = np.zeros((SPAN, 3, count))
    results = np.zeros((SPAN, 3, 15, 10))
    orders = np.zeros((SPAN, 15))
    for phase in range(SPAN):
        first = month.initial + phase
        times = month.view.panel.time[first::SPAN]
        days = (times // 86400 + 3) % 7
        for i in range(15):
            if i == 0:
                skip = np.zeros(len(times), bool)
            elif i <= 7:
                skip = days == i - 1
            else:
                skip = np.arange(len(times)) % 7 == i - 8
            orders[phase, i] = skip.sum()
            for lag in (1, 2):
                adjusted, scheduled = shift(raw, first, lag, SPAN, skip, None)
                for j in (0, 1) if lag == 1 else (2,):
                    result, pnl = execute(
                        month, adjusted, first, lag, scheduled, 10000.0, FEES[j], i == 0, SPAN
                    )
                    assert result[6] < 0.0
                    results[phase, j, i] = result
                    if i == 0:
                        positions[phase, j] = pnl
    file = FOLDER / f"{stamp}.npz"
    with file.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            positions=positions,
            summary=results,
            orders=orders,
            calendar=month.view.panel.time[month.initial :],
        )
    file.with_suffix(".tmp").replace(file)
    print(stamp, results.shape, flush=True)
    return results[:, :, :, 0].size


def generate():
    FOLDER.mkdir(parents=True, exist_ok=True)
    dates = month_edges(timestamp("2022-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        total = sum(pool.map(sweep, dates))
    print(len(dates), total)


def assess():
    prior = []
    rows = []
    training = []
    for file in sorted(FOLDER.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            net, summary, orders, calendar = [data[q] for q in ("positions", "summary", "orders", "calendar")]
        earlier = prior[-12:]
        prior.append((calendar, net))
        if len(earlier) < 12:
            continue
        income = np.concatenate([v for _, v in earlier], axis=2)[:, :, :-24]
        time = np.concatenate([v for v, _ in earlier])[:-24]
        assert time[-1] + 25 * 3600 == calendar[0]
        realized = np.einsum("k,nks->ns", [0.6, 0.2, 0.2], income)
        week = (time // 86400 + 3) % 7
        profile = np.stack([realized[:, week == j].mean(1) for j in range(7)], axis=1)
        pooled = profile.mean(0)
        for h in range(SPAN):
            low = int(np.argmin(profile[h]))
            high = int(np.argmax(profile[h]))
            common = int(np.argmin(pooled))
            training.append([file.stem, h, utc(time[-1] + 3600), low, high, common, *profile[h].tolist()])
            for tag, idx in (
                ("按期调仓", 0),
                ("避开本起点弱日", low + 1),
                ("避开强日", high + 1),
                ("共同弱日", common + 1),
            ):
                for tier, name in enumerate(LABELS):
                    row = summary[h, tier, idx]
                    rows.append(
                        [file.stem, h, tag, name, len(calendar), idx - 1, orders[h, idx], *row.tolist()]
                    )
            for d in range(7):
                for tag, idx in (
                    (f"固定星期{d + 1}", d + 1),
                    (f"序号{d + 1}", d + 8),
                    (f"偏移弱日{d}", (low + d) % 7 + 1),
                ):
                    for tier, name in enumerate(LABELS):
                        result = summary[h, tier, idx]
                        rows.append(
                            [
                                file.stem,
                                h,
                                tag,
                                name,
                                len(calendar),
                                idx - 1,
                                orders[h, idx],
                                *result.tolist(),
                            ]
                        )
    write_csv(
        FOLDER / "calendar.csv",
        [
            "月份",
            "相位",
            "方法",
            "情景",
            "小时",
            "交易日编号",
            "跳过次数",
            "净收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "名义持仓",
            "耗尽",
            "低点",
            "亏损合计",
            "盈利合计",
        ],
        rows,
    )
    write_csv(
        FOLDER / "selection.csv",
        ["月份", "相位", "训练截止 UTC", "弱日", "强日", "共同弱日", *[f"星期{d + 1}" for d in range(7)]],
        training,
    )
    print(len(rows), len(training), flush=True)


if __name__ == "__main__":
    generate()
    assess()
