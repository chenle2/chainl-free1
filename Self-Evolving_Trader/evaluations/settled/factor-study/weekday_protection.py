from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv
import numpy as np

from schedule_profiles import rebalance
from weekday_check import (
    FOLDER,
    FEES,
    LABELS,
    sample_month,
    utc,
    timestamp,
    month_edges,
    SPAN,
    shift,
    write_csv,
)
from sim.regime_replay import risk_metrics
from sim.strategy_replay import PathResult

with (FOLDER / "selection.csv").open(encoding="utf-8-sig") as stream:
    CHOICES = {(r[0], int(r[1])): (int(r[3]), int(r[5])) for r in list(csv.reader(stream))[1:]}
MODES = (
    "原调仓",
    "弱日跳过",
    "弱日保留并调整规模",
    "减少一半调仓",
    "单币逆向超10%照常调仓",
    "原仓位风险上限",
    "持仓急变时正常调仓",
    "只延后首次建仓",
    "保留首次调仓",
)


def allocations(raw, month, first, lag, days, weak):
    times = np.arange(first, len(raw), 48)
    slot = times - 1 - lag
    original = raw[slot]
    before = np.vstack([np.zeros_like(original[:1]), original[:-1]])
    calendar = days == weak
    fresh = np.arange(len(calendar)) == 0
    close = month.view.panel.close
    prior = close[slot]
    move = prior / close[slot - 48] - 1.0
    side = np.sign(before)
    turbulent = np.any((abs(move) > 0.15) & (side != 0.0), axis=1)
    submitted = np.zeros_like(raw)
    submitted[slot] = original
    for mode, name in enumerate(MODES):
        mask = calendar.copy()
        if mode == 0:
            mask[:] = False
        if mode == 6:
            mask &= ~turbulent
        if mode == 7:
            mask &= fresh
        if mode == 8:
            mask &= ~fresh
        if mode in (0, 1, 6, 7, 8):
            weights, active = shift(raw, first, lag, 48, mask, None)
        else:
            choice = before
            if mode == 3:
                choice = 0.5 * original + 0.5 * before
            if mode == 4:
                choice = np.where((side * move < -0.1).any(axis=1, keepdims=True), original, before)
                choice[fresh] = 0
            if mode == 5:
                costs = before * (1.0 + move)
                choice = np.clip(costs, -0.25, 0.25)
                choice /= np.maximum(1.0, abs(choice).sum(1, keepdims=True))
            weights = submitted.copy()
            weights[slot[mask]] = choice[mask]
            active = np.arange(len(raw) - first) % 48 == 0
        yield name, weights, active, int(mask.sum())


def execute(month, raw, first, lag, active, bound, cost, equity):
    v = month.view
    p = v.panel
    n = len(p.time) - first
    log = np.zeros((n, len(p.symbols) + 2))
    results = rebalance(
        p.open,
        p.close,
        v.volume,
        p.funding,
        np.broadcast_to(p.ticks, p.open.shape),
        v.step,
        v.minimum,
        v.min_amount,
        v.live,
        raw,
        first,
        active,
        equity,
        bound,
        cost.spread,
        cost.slippage,
        cost.commission,
        lag,
        0.005,
        0.0025,
        0.25,
        (0.0, False, 1, lag, 0.0),
        log,
    )
    phase = first - month.initial
    net = np.r_[np.zeros(phase), results[0]]
    cut = month.stop_index(phase, equity, net, log)
    if cut < len(net):
        net[cut:] = 0.0
        net[cut] = -equity - net[:cut].sum()
    assert results[6] <= 1.0001
    low = np.min(
        log[:, 0] + np.sum(log[:, 2:] * np.where(log[:, 2:] < 0, p.high[first:], p.low[first:]), axis=1)
    )
    result = risk_metrics(PathResult(net, results[2], results[3], results[4], results[7], cut, low), equity)
    return result, net, log


def run(interval):
    tag, month, raw = sample_month(interval)
    rows = []
    with np.load(FOLDER / f"{tag}.npz", allow_pickle=False) as cache:
        reference = cache["summary"]
    for i in range(48):
        first = month.initial + i
        when = month.view.panel.time[first::SPAN]
        days = (when // 86400 + 3) % 7
        for key, weak in zip(("自身记录", "共同记录"), CHOICES[tag, i]):
            for lag in (1, 2):
                for method, target, active, switch in allocations(raw, month, first, lag, days, weak):
                    for j in (0, 1) if lag == 1 else (2,):
                        record, _, _ = execute(month, target, first, lag, active, 10000.0, FEES[j], 10000.0)
                        if method in MODES[:2]:
                            sample = reference[i, j, 0 if method == MODES[0] else 1 + weak]
                            np.testing.assert_allclose(record, sample, atol=1.0e-6, rtol=0)
                        rows.append(
                            [
                                tag,
                                i,
                                key,
                                method,
                                LABELS[j],
                                (interval[1] - interval[0]) // 3600,
                                switch,
                                *record.tolist(),
                            ]
                        )
    print(tag, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(run, dates), [])
    write_csv(
        FOLDER / "risks.csv",
        [
            "月份",
            "启动",
            "筛选",
            "规则",
            "条件",
            "小时",
            "触发",
            "收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "敞口",
            "耗尽",
            "不利估值",
            "负收益",
            "正收益",
        ],
        rows,
    )
    print(len(rows), sum(r[13] >= 0 for r in rows))
