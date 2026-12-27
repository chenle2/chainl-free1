from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from assemble import ARCHIVE, ROOT, POOLS
from direct_positions import holdings
from sim.basket import utc, timestamp
from sim.rate_fit import month_edges, sample, inventory, simulate
from sim.rate_audit import write_csv, estimate
from sim.position_signals import load
from turnover_limits import CASES


def average(raw, span):
    return pd.DataFrame(raw).rolling(span, min_periods=int(np.ceil(0.85 * span))).mean().to_numpy()


def candidates(state, first):
    large = state.entries[:, :, 3]
    crowd = state.entries[:, :, 4]
    pair = large - crowd
    previous = average(pair, 24)
    anchor = average(pair, 168)[first - 3]
    return {
        "持仓与账户差异": pair,
        "月初固定": np.broadcast_to(anchor, pair.shape),
        "过去6小时均值": average(pair, 6),
        "过去24小时均值": previous,
        "过去72小时均值": average(pair, 72),
        "偏离前24小时均值": pair - np.vstack([np.full_like(previous[0], np.nan), previous[:-1]]),
        "大户持仓": large,
        "全体账户反向": -crowd,
    }


def contributions(view, first, costs, lag, account, book):
    frame = view.panel
    held = book[:, 2:]
    before = np.vstack([np.zeros((1, held.shape[1])), held[:-1]])
    closing = frame.close[first:]
    opening = frame.open[first:]
    previous = frame.close[first - 1 : -1]
    ticks = np.broadcast_to(frame.ticks, frame.open.shape)[first:]
    activity = view.volume[first - 1 - lag : -1 - lag]
    volume = np.abs(held - before) * opening
    spot = before * (opening - previous) + held * (closing - opening)
    funding = before * frame.funding[first:]
    structure = vars(costs)
    fee = estimate(volume, opening, activity, ticks, structure) + 0.002 * volume * (~view.live[first:])
    fee[-1] += estimate(abs(held[-1]) * closing[-1], closing[-1], activity[-1], ticks[-1], structure)
    net = spot - fee - funding
    np.testing.assert_allclose(
        [net.sum(), fee.sum(), funding.sum(), volume.sum(), (abs(held) * closing).sum()],
        [account[0].sum(), account[2], account[3], account[5], account[7]],
        atol=1.0e-6,
    )
    return np.stack([x.sum(axis=0) for x in (spot, fee, funding, net, volume, abs(held) * closing)], axis=1)


def chunk(dates):
    left, right = dates
    label = utc(left)[:7]
    view, first = sample(POOLS[int(label[:4])], "20", left, right)
    state = load(ARCHIVE, view.panel)
    summary = []
    coins = []
    symbols = view.panel.symbols
    for name, scores in candidates(state, first).items():
        desired = holdings(scores, view.live, 1)
        for step in (6, 12, 24):
            for phase in range(step):
                for tier, cost, lag in CASES:
                    point = first + phase
                    if tier == "正常":
                        report, book = inventory(
                            view, desired, point, step, 10000.0, 10000.0, cost, lag, 0.005, 0.0025, 0.25
                        )
                        if report[1] < 1.0:
                            stats = contributions(view, point, cost, lag, report, book)
                            for i, s in enumerate(symbols):
                                coins.append([label, name, step, phase, s, *stats[i].tolist()])
                    else:
                        report = simulate(view, desired, point, step, 10000.0, 10000.0, cost, lag, 0.005)
                    net, drawdown, fee, carry, n, size, maximum, gross = report
                    assert maximum <= 1.000001
                    days = np.r_[np.zeros(phase), net].reshape(-1, 24).sum(1)
                    summary.append(
                        [
                            label,
                            name,
                            step,
                            phase,
                            tier,
                            len(net) + phase,
                            net.sum(),
                            drawdown * 100,
                            fee,
                            carry,
                            n,
                            size,
                            gross,
                            days.max(),
                            days.min(),
                        ]
                    )
    print(label, len(summary), flush=True)
    return summary, coins


def main(workers):
    months = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    paths, assets = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for series, stock in pool.map(chunk, months):
            paths += series
            assets += stock
    known = {}
    with (ROOT / "retention-months.csv").open(encoding="utf-8-sig") as src:
        for r in list(csv.reader(src))[1:]:
            if r[1] == "标准":
                known[r[0], int(r[2]), int(r[3]), r[4]] = np.asarray(r[5:], float)
    matched = 0
    for path in paths:
        if path[1] == "持仓与账户差异":
            np.testing.assert_allclose(path[5:], known[path[0], path[2], path[3], path[4]], atol=1.0e-7)
            matched += 1
    assert matched == len(known)
    write_csv(
        ROOT / "decomposition-paths.csv",
        [
            "月份",
            "策略",
            "周期",
            "启动小时",
            "情景",
            "总小时",
            "净收益",
            "回撤",
            "成本",
            "资金费支出",
            "换仓笔数",
            "换仓额",
            "累计名义仓位",
            "最佳日",
            "最差日",
        ],
        paths,
    )
    write_csv(
        ROOT / "decomposition-assets.csv",
        [
            "月份",
            "策略",
            "周期",
            "启动小时",
            "合约",
            "价格损益",
            "交易成本",
            "资金费支出",
            "净收益",
            "换仓额",
            "累计名义仓位",
        ],
        assets,
    )
    print(
        "observations",
        len(paths),
        len(assets),
        "verified",
        matched,
        "losses",
        sum(v[7] >= 100 for v in paths),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=14)
    main(cli.parse_args().workers)
