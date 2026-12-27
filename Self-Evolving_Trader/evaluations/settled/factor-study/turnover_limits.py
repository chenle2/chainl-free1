from __future__ import annotations

import csv
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from assemble import ROOT, ARCHIVE, POOLS
from direct_positions import holdings
import numpy as np
from sim.basket import timestamp, utc
from sim.engine import ExecutionCosts
from sim.position_signals import load
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges, sample, simulate
from position_limits import rating, arrange, CONFIGS


CASES = (
    ("正常", ExecutionCosts(4.0, 1.0, 5.0), 1),
    ("增加成本", ExecutionCosts(10.0, 3.0, 5.0), 1),
    ("信号延迟", ExecutionCosts(4.0, 1.0, 5.0), 2),
)
START = timestamp("2023-01-01")
END = timestamp("2026-12-25")


def run(dates):
    left, right = dates
    period = utc(left)[:7]
    view, first = sample(POOLS[int(period[:4])], "20", left, right)
    obs = load(ARCHIVE, view.panel)
    score, valid = rating(view.panel, view.live, obs)
    raw = holdings(obs.entries[:, :, 3] - obs.entries[:, :, 4], view.live, 1)
    results = []
    daily = []
    for name, params in CONFIGS.items():
        for span in (6, 12, 24):
            for phase in range(span):
                for tier, fees, lag in CASES:
                    origin = first + phase - 1 - lag
                    w = arrange(score, valid, span, origin, *params)
                    if name == "标准":
                        i = slice(origin, None, span)
                        np.testing.assert_array_equal(w[i], raw[i])
                    net, loss, cost, funding, count, amount, max_gross, gross = simulate(
                        view, w, first + phase, span, 10000.0, 10000.0, fees, lag, 0.005
                    )
                    assert max_gross <= 1.00001
                    total = np.r_[np.zeros(phase), net].reshape(-1, 24).sum(1)
                    results.append(
                        [
                            period,
                            name,
                            span,
                            phase,
                            tier,
                            net.size + phase,
                            net.sum(),
                            loss * 100.0,
                            cost,
                            funding,
                            count,
                            amount,
                            gross,
                            total.max(),
                            total.min(),
                        ]
                    )
                    if tier == "正常":
                        daily.append(total)
    filename = ROOT / "retention-days" / (period + ".npz")
    np.savez_compressed(filename, days=daily)
    print(period, len(results), flush=True)
    return results


def main(workers):
    tasks = month_edges(START, END)
    (ROOT / "retention-days").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = sum(pool.map(run, tasks), [])
    with (ROOT / "direct-months.csv").open(encoding="utf-8-sig") as f:
        known = {
            (r[0], int(r[3]), int(r[4]), r[5]): np.asarray(r[6:], float)
            for r in list(csv.reader(f))[1:]
            if r[1].startswith("大户持仓比") and r[2] == "1" and int(r[3]) <= 24
        }
    audit = 0
    for row in results:
        month, name, period, phase, scenario = row[:5]
        if name == "标准" and phase < 6:
            prev = known[month, period, phase, scenario]
            np.testing.assert_allclose(row[5:], prev, atol=1.0e-7)
            audit += 1
    assert len(known) == audit
    write_csv(
        ROOT / "retention-months.csv",
        [
            "月份",
            "调仓规则",
            "调仓周期",
            "月初首笔小时",
            "成本或延迟",
            "小时数",
            "净收益",
            "月内最大回撤 %",
            "交易成本",
            "资金费净支出",
            "成交笔数",
            "换仓额",
            "名义敞口之和",
            "最佳日净收益",
            "最差日净收益",
        ],
        results,
    )
    print("completed", len(results), "matched", audit, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=14)
    main(cli.parse_args().workers)
