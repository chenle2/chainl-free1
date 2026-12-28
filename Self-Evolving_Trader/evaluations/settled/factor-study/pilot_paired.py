from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pressure_audit import HOME
from pressure_shock_orders import setup, STORAGE, FEED, PRICES
from pilot_public_book import ROOT as PAPERS
from pilot_spot_archives import ROOT as CASH
from pilot_carry_engine import matched
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv

DEST = HOME / "matched-carry-118"
PLAN = DEST.with_suffix(".json")
KEY = "1e997bc05d376640b1a08a1052bcc1a760c30e900063cccc1efaaeef3bdf2293"
RULES = read(PLAN)["design"]
STOCK = {}
PHASES = [("压力", 0, 365 * 1440), ("四年", 365 * 1440, 1819 * 1440)]


def signposts(rate):
    days = len(rate) // 24
    payments = rate.reshape(-1, 24).sum(1)
    a = np.zeros((days, 5), dtype=bool)
    b = np.zeros((days, 5), dtype=bool)
    positive = np.zeros(days)
    for i in range(1, days):
        weekly = payments[i - 7 : i].sum() if i >= 7 else 0.0
        monthly = payments[i - 30 : i].sum() if i >= 30 else 0.0
        positive[i] = weekly
        a[i] = [weekly > 0.0, True, monthly > 0.005, monthly > 0.0, weekly > 0.0]
        b[i] = [
            np.all(positive[i - 2 : i + 1] <= 0.0) if i >= 9 else False,
            False,
            monthly <= 0.0,
            monthly <= 0.0,
            False,
        ]
    return a, b


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    current = read(PAPERS / "1798423200/intent.json")["rules"]["spot"]["rules"]
    marks = read(CASH / "proof.json")
    for name in RULES["标的"]:
        now = current[name]
        spec = np.array([float(now[k]) for k in ("step", "minimum", "tick", "notional")])
        path = CASH / "minute" / (name + ".npy")
        assert digest(path) == marks["symbols"][name]
        start = (timestamp("2022-01-01") - timestamp("2021-01-01")) // 60
        raw = np.load(path, mmap_mode="r", allow_pickle=False)[start : start + 1819 * 1440]
        parts = []
        for y in range(2022, 2027):
            k = (y, 0)
            src = STORAGE[k][0]
            for m, (a, b) in enumerate(src.spans):
                j = list(src.symbols[a]).index(name)
                assert src.clock[a] == timestamp(f"{y}-{m + 1:02d}-01")
                assert np.all(src.hour[a:b, j, 5] > 0.0)
                rule = np.column_stack([np.tile(src.lot[m, :, j], (b - a, 1)), src.hour[a:b, j, 4]])
                parts.append(
                    (
                        FEED[k][a:b, :, j].reshape(-1, 5),
                        PRICES[k][a:b, :, j].reshape(-1, 4),
                        src.hour[a:b, j, 2],
                        rule,
                        src.hour[a:b, j, 2] / src.hour[a:b, j, 0],
                    )
                )
        tape, mark, fee, monthly, rates = [np.concatenate(block) for block in zip(*parts, strict=True)]
        assert len(fee) * 60 == len(tape) == len(mark) == len(raw) == 1819 * 1440
        arrivals, stops = signposts(rates)
        truncated, _ = signposts(rates[: 1200 * 24])
        np.testing.assert_array_equal(truncated, arrivals[:1200])
        STOCK[name] = raw, tape, mark, fee, monthly, arrivals, stops, spec
    print("两市校准", len(STOCK), flush=True)


def run(group):
    name, method, lag, leverage, level = group
    quote, market, mark, fee, steps, entry, exit_, limits = STOCK[name]
    spread, commission, derivative = RULES["滑点与费率"][level]
    params = np.array(
        [80.0, 24.5, lag, leverage, commission / 10000.0, derivative / 10000.0, spread / 10000.0, 0.8]
    )
    results = []
    orders = []
    days = []
    for label, start, end in PHASES:
        initial = timestamp("2022-01-01")
        final, nav, payload, events, cushion, mincash, left, q = matched(
            start, end, quote, market, mark, fee, steps, entry[:, method], exit_[:, method], limits, params
        )
        curve = np.r_[80.0, nav]
        dd = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
        loss = 100.0 * np.nanmin(curve[60:] / curve[:-60] - 1.0)
        severe = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
        total = payload.sum(0)
        assert abs(total[2] - events[:, 4].sum()) < 1.0e-7
        amounts = nav[1439::1440] - payload[:, 0]
        assert np.isfinite(amounts).all() and abs(amounts.sum() - final + 80.0) < 1.0e-6
        head = [*group, label]
        record = [
            *head,
            len(nav) // 60,
            final,
            final - 80.0,
            (final - 80.0) * 60 / len(nav),
            dd,
            loss,
            severe,
            payload[:, 6].max(),
            total[1],
            total[2],
            final - 80.0 - total[1] + total[2],
            int(total[4]),
            int(total[5]),
            int(total[3]),
            int(np.isnan(curve).sum()),
            cushion,
            mincash,
            left,
            q,
            len(events),
        ]
        results.append(record)
        if lag == 1 and leverage == 1 and not level:
            for i, day in enumerate(amounts):
                days.append([*head, initial + start * 60 + i * 86400, day, *payload[i]])
        for r in events:
            orders.append([*head, initial + int(r[0]) * 60, *r[1:]])
    return results, orders, days


def main(n):
    now = time.time()
    prepare()
    tasks = [
        (s, i, d, lev, c)
        for s in RULES["标的"]
        for i in range(5)
        for d in RULES["等待"]
        for lev in RULES["杠杆"]
        for c in (0, 1)
    ]
    results = {tasks[0]: run(tasks[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(run, k): k for k in tasks[1:]}
        for job in as_completed(active):
            results[active[job]] = job.result()
    rows, trades, days = ([v for t in tasks for v in results[t][i]] for i in range(3))
    header = "合约 方式 腿间等待 逐仓 高费用 样本 "
    names = (
        header
        + "小时 期末 净收益 每小时 回撤 最差小时 最差日 最大日损 资金收入 手续费 价差及其余 持仓分钟 敞口分钟 未成交分钟 缺价分钟 最低保证比例 最低现金 现货数量 空头数量 成交笔数"
    )
    details = header + "时刻 序号 数量 价格 费 现金 现货持有 期货持有 参考价 净值 开仓序号"
    daily = header + "日界 净额 期初 资金费 手续费 未成交分钟 持仓分钟 敞口分钟 最大日损"
    files = {}
    DEST.mkdir(exist_ok=True, parents=True)
    for title, cols, values in [("reports", names, rows), ("orders", details, trades), ("days", daily, days)]:
        assert all(len(x) == len(cols.split()) for x in values), title
        path = DEST / (title + ".csv")
        write_csv(path, cols.split(), values)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_carry_engine.py")),
            files=files,
            seconds=time.time() - now,
        ),
    )
    print("等量配对", len(trades), len(rows), utc(timestamp("2022-01-01")), time.time() - now)


if __name__ == "__main__":
    main(int(sys.argv[1]))
