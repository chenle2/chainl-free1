from __future__ import annotations

import numpy as np
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from sim.market_state import signals
from sim.risk_evidence import triggers
from sim.basket import timestamp, utc
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.rate_fit import friction, sample, month_edges
from assemble import ROOT, POOLS

P = ROOT / "iteration/recovery"
RULE = read(P / "criteria.json")
SIDE = {1: "等权多头", -1: "等权空头"}
LABELS = ("常规", "高成本", "信号延迟一小时")


def affected(context, sign):
    rel = sign * context.relative
    pressure = sign * context.imbalance
    fee = sign * context.funding
    flag = (rel < -0.85) & (pressure < -0.025)
    accrual = (rel < -0.4) & (fee > 5.0)
    return flag.astype(np.uint8) + accrual.astype(np.uint8) * 2


def cases(v, context, signal, sign, t, j):
    p = v.panel
    slot = t - 2
    step = v.step[j]
    amount = math.floor(500 / p.open[t, j] / step + 1.0e-9)
    units = (amount - amount // 2) * step
    if abs(units) < v.minimum[j] or not np.all(v.live[t : t + 3, j]):
        return []
    result = []
    for i, lag in enumerate((0, 0, 1)):
        a = t + lag
        b = a + 1
        first = p.open[a, j]
        last = p.open[b, j]
        init = units * first
        settle = units * last
        limit = v.volume[slot, j] * 0.0025
        if init > limit or settle > v.volume[slot + 1, j] * 0.0025 or min(init, settle) < v.min_amount[j]:
            return []
        costs = RULE["fee"][int(i == 1)]
        tick = np.broadcast_to(p.ticks, p.open.shape)
        now = friction(init, first, tick[a, j], v.volume[slot, j], *costs)
        later = friction(settle, last, tick[b, j], v.volume[slot + 1, j], *costs)
        price = sign * (last - first) * units
        carry = -sign * units * p.funding[b, j]
        marked = price + carry - now - later
        deferred = price + carry - now + later
        result.append(
            [
                utc(p.time[t]),
                p.symbols[j],
                SIDE[sign],
                int(signal[slot - 1, j]),
                LABELS[i],
                context.relative[slot, j],
                context.imbalance[slot, j],
                context.funding[slot, j],
                init,
                price,
                carry,
                now,
                later,
                marked,
                deferred,
                bool(signal[slot + 1, j]),
            ]
        )
    return result


def month(job):
    a, b = job
    v, first = sample(POOLS[int(utc(a)[:4])], "20", a, b)
    p = v.panel
    ctx = signals(p, np.full((*p.close.shape, 4), np.nan))
    all_rows = []
    counts = []
    for sign in (1, -1):
        history = affected(ctx, sign)
        restore = (history[first - 3 : -5] > 0) & (history[first - 2 : -4] == 0)
        count = total = 0
        next_entry = {}
        for i, j in zip(*np.where(restore)):
            t = i + first
            if t < next_entry.get(j, first):
                continue
            next_entry[j] = t + 6
            total += 1
            assert t + 2 < len(p.time)
            for z in (t - 3, t - 2):
                x, y = triggers(0.05 * sign, ctx.relative[z, j], ctx.imbalance[z, j], ctx.funding[z, j])
                assert int(x) + 2 * int(y) == history[z, j]
            rs = cases(v, ctx, history, sign, t, j)
            count += int(bool(rs))
            all_rows.extend(rs)
        counts.append([utc(a)[:7], SIDE[sign], int(restore.sum()), total, count, total - count])
    return all_rows, counts


def summarize(groups):
    summary = []
    rng = np.random.default_rng(RULE["seed"])
    for a, b in (("2023-01-01", "2026-01-01"), ("2026-01-01", "2026-12-25")):
        days = (timestamp(b) - timestamp(a)) // 86400
        idx = (rng.integers(days, size=(5000, (days + 27) // 28, 1)) + np.arange(28)) % days
        w = np.stack([np.bincount(v, minlength=days) for v in idx.reshape(5000, -1)[:, :days]])
        for sign in SIDE.values():
            for name in LABELS:
                for trigger in ("全部", 1, 2, 3):
                    records = [
                        r
                        for r in groups
                        if r[2] == sign
                        and r[4] == name
                        and a <= r[0] < b
                        and (trigger == "全部" or r[3] == trigger)
                    ]
                    if not records:
                        continue
                    timing = np.array([(timestamp(r[0]) - timestamp(a)) // 86400 for r in records])
                    pnl = np.array([r[9:16] for r in records], float)
                    n = np.bincount(timing, minlength=days)
                    agg = np.bincount(timing, weights=pnl[:, 4], minlength=days)
                    repetitions = w @ n
                    use = repetitions > 0
                    ci = np.quantile(((w @ agg)[use] / repetitions[use]), [0.025, 0.975])
                    summary.append(
                        [
                            a,
                            b,
                            sign,
                            name,
                            trigger,
                            len(pnl),
                            int((n > 0).sum()),
                            *pnl.mean(0),
                            float(np.median(pnl[:, 4])),
                            float(np.mean(pnl[:, 4] > 0)),
                            *ci,
                            float(np.mean(np.sort(pnl[:, 4])[:-3])) if len(pnl) > 3 else None,
                        ]
                    )
    return summary


def main():
    assert digest(P / "criteria.json") == "d6c5ab1dd9ffa17ae4a25b3edd8bc1b7e71a749567685fcde138c4ac12648383"
    calendar = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(month, calendar))
    records = sum([r[0] for r in out], [])
    counts = sum([r[1] for r in out], [])
    assert sum(r[4] for r in counts) * 3 == len(records)
    stats = summarize(records)
    write_csv(
        P / "pairs.csv",
        [
            "开始",
            "合约",
            "方向",
            "上次条件",
            "情景",
            "相对动量",
            "主动成交差",
            "资金费",
            "恢复名义额",
            "价格贡献",
            "资金费贡献",
            "本次费用",
            "期末费用",
            "恢复与维持半仓的净差",
            "恢复与推迟一小时的净差",
            "下一小时再次触发",
        ],
        records,
    )
    write_csv(P / "counts.csv", ["月", "方向", "解除", "去重", "可执行", "条件受限"], counts)
    write_csv(
        P / "summary.csv",
        [
            "开始",
            "截止",
            "方向",
            "费用",
            "上次条件",
            "事件",
            "交易日",
            "价格贡献",
            "资金费贡献",
            "进入成本",
            "恢复成本",
            "相对维持半仓",
            "相对等一小时",
            "下一小时复发比例",
            "中位数",
            "正增量占比",
            "28日下界",
            "28日上界",
            "去最高三次",
        ],
        stats,
    )
    print(len(records), len(stats), sum(r[-1] for r in counts))


if __name__ == "__main__":
    main()
