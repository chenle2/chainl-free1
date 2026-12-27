from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from sim.signals import changes, volatility, ema
from sim.net_rate import weights
from sim.adaptive import normalized
from sim.position_signals import load
from participants import relative
from assemble import ARCHIVE
from weekday_check import sample_month, FOLDER, utc, timestamp, month_edges, FEES, LABELS, write_csv
from weekday_protection import execute, CHOICES
from deferral import shift


def choices(view):
    p = view.panel
    stock = load(ARCHIVE, p)
    big = stock.entries[:, :, 3]
    holders = stock.entries[:, :, 4]
    z = np.log(p.close)
    funding = 0.35 * normalized(ema(-p.funding / p.open, 336))
    volatility_ = volatility(changes(z, 1), 144)
    momentum = changes(z, 336) / (volatility_ * np.sqrt(336))
    raw = momentum + funding
    bonus = 0.25 * relative(big - holders, view.live)
    conflict = momentum * funding < 0.0
    extremes = abs(changes(z, 168)) >= np.log(2.0)
    unusual = volatility_ > 2.0 * np.median(volatility_, axis=1, keepdims=True)
    large = 0.25 * relative(big, view.live)
    small = 0.25 * relative(-holders, view.live)
    yield "仅动量与资金费", raw
    yield "持仓相对全体", raw + bonus
    yield "仅使用大户持仓比", raw + large
    yield "仅使用全体账户反向", raw + small
    yield "大户持仓为主", raw + 0.25 * relative(big - 0.25 * holders, view.live)
    yield "仅在近一日持仓比改善时调整", raw + np.where(bonus * changes(big, 24) > 0.0, bonus, 0.0)
    yield "方向冲突降低一半", raw + np.where(conflict, 0.5 * bonus, bonus)
    yield "方向冲突停用", raw + np.where(conflict, 0.0, bonus)
    yield "强冲突停用", raw + np.where(conflict & (abs(funding) > 1.0) & (abs(momentum) > 1.0), 0.0, bonus)
    yield "周价格超两倍停用", raw + np.where(extremes, 0.0, bonus)
    yield "波动超过同组两倍停用", raw + np.where(unusual, 0.0, bonus)
    yield "周价格或波动超限停用", raw + np.where(unusual | extremes, 0.0, bonus)
    yield "分数最多变化一半", raw + np.clip(bonus, -0.5 * abs(raw), 0.5 * abs(raw))
    yield "分数最多变化四分之一", raw + np.clip(bonus, -0.25 * abs(raw), 0.25 * abs(raw))
    yield "弱化持仓比", raw + 0.4 * bonus
    yield "仅资金费方向一致时采用", raw + np.where(funding * bonus > 0.0, bonus, 0.0)
    yield "仅价格方向一致时采用", raw + np.where(momentum * bonus > 0.0, bonus, 0.0)
    yield "需大户方向与相对指标一致", raw + np.where(large * bonus > 0.0, bonus, 0.0)


def measure(job):
    a, b = job
    tag, mo, original = sample_month(job)
    out = []
    for label, signal in choices(mo.view):
        positions = weights(signal, 1, "both", 2)
        if label == "仅动量与资金费":
            np.testing.assert_array_equal(positions, original)
        for phase in range(48):
            first = mo.initial + phase
            grid = mo.view.panel.time[first::48]
            skip = (grid // 86400 + 3) % 7 == CHOICES[tag, phase][1]
            skip[0] = False
            for lag in (1, 2):
                applied, active = shift(positions, first, lag, 48, skip, None)
                points = np.arange(first - lag - 1, len(signal) - lag - 1, 48)
                changed = np.sum((np.max(abs(original[points] - positions[points]), axis=1) > 1.0e-9) & ~skip)
                for j in (0, 1) if lag == 1 else (2,):
                    values, pnl, book = execute(mo, applied, first, lag, active, 10000.0, FEES[j], 10000.0)
                    days = pnl.reshape(-1, 24).sum(1)
                    event = sum(days[day - 1] for day in (4, 11)) if tag == "2026-12" else 0.0
                    out.append([tag, phase, label, LABELS[j], len(pnl), changed, event, *values.tolist()])
    print(tag, len(out), flush=True)
    return out


if __name__ == "__main__":
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        rows = sum(pool.map(measure, dates), [])
    write_csv(
        FOLDER / "conflict.csv",
        [
            "月",
            "相位",
            "方法",
            "情景",
            "小时",
            "不同调仓次数",
            "两个事件日",
            "收益",
            "回撤",
            "费用",
            "资金费",
            "交易次数",
            "名义持仓",
            "耗尽",
            "最低不利估值",
            "亏损",
            "盈利",
        ],
        rows,
    )
    print(len(rows), sum(r[13] >= 0 for r in rows))
