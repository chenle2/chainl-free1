from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import math
from sim.market_state import signals, recent_observations
from sim.position_signals import load
from sim.rate_fit import sample, month_edges, friction
from sim.group_ledger import read
from sim.rate_audit import write_csv
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from assemble import ROOT, ARCHIVE, POOLS

HOME = ROOT / "iteration/activity"
SPEC = read(HOME / "gate.json")
CUTOFF = SPEC["condition"]
STRESS = ("常规", "加成本", "延迟一小时")


def estimates(v, t, j):
    p = v.panel
    first = t - 1 - SPEC["lag"]
    start = p.open[t, j]
    step = v.step[j]
    units = math.floor(SPEC["initial_exposure"] / start / step + 1.0e-9) * step
    half = math.floor(SPEC["cut"] * units / step + 1.0e-9) * step
    if half < v.minimum[j] or half * start < v.min_amount[j]:
        return None
    events = []
    for h in SPEC["horizons"]:
        for k, delay in enumerate((0, 0, SPEC["alternative_lag"] - SPEC["lag"])):
            enter = t + delay
            exit_t = enter + h
            a, b = p.open[enter, j], p.open[exit_t, j]
            if not v.live[enter : exit_t + 1, j].all() or half * b < v.min_amount[j]:
                return None
            if half * a > v.volume[first, j] * 0.0025 or half * b > v.volume[exit_t - 2, j] * 0.0025:
                return None
            tick = np.broadcast_to(p.ticks, p.open.shape)
            fees = SPEC["charges"][int(k == 1)]
            before = friction(half * a, a, tick[enter, j], v.volume[first, j], *fees)
            after = friction(half * b, b, tick[exit_t, j], v.volume[exit_t - 2, j], *fees)
            price = half * (b - a)
            interest = -half * math.fsum(p.funding[enter + 1 : exit_t + 1, j])
            amount = units * start
            net = price + interest - before - after
            if not math.isfinite(net):
                raise ValueError("无效行情")
            events.append((h, STRESS[k], amount, price, interest, before + after, net, net * 1.0e4 / amount))
    return events


def examine(bounds):
    a, b = bounds
    month = utc(a)[:7]
    v, start = sample(POOLS[int(month[:4])], "20", a, b)
    p = v.panel
    stock = load(ARCHIVE, p).entries
    extra = recent_observations(np.full_like(p.close, np.nan), stock, p)
    state = signals(p, extra)
    assert len(p.symbols) == 20 and p.time[start] == a
    sl = slice(start - 1 - SPEC["lag"], len(p.time) - max(SPEC["horizons"]) - 1 - 1 - SPEC["lag"])
    weak = (
        (state.relative[sl] < CUTOFF["relative_max"])
        & (state.imbalance[sl] < CUTOFF["active_max"])
        & v.live[sl]
    )
    valid = np.isfinite(extra[sl, :, 1]) & state.external[sl, 1, None]
    relative_volume = np.exp(state.activity[sl])
    quiet = relative_volume < CUTOFF["activity_ratio_max"]
    falling = extra[sl, :, 1] < CUTOFF["oi_change_max"]
    group = 2 * quiet.astype(int) + falling.astype(int)
    logs = []
    tally = Counter()
    for mode, filter_ in (("四组", weak & valid), ("双条件", weak & valid & quiet & falling)):
        clocks = defaultdict(int)
        for i, j in zip(*np.where(filter_)):
            cur = start + i
            decision = int(p.time[cur])
            slot = cur - 1 - SPEC["lag"]
            assert p.time[slot] + 3600 == decision - 3600
            assert p.time[cur + 25] < b
            if clocks[j] > decision:
                continue
            clocks[j] = decision + 86400
            tally[mode] += 1
            values = estimates(v, cur, j)
            if values is None:
                tally[mode + "无有效成交量"] += 1
                continue
            line = [
                month,
                utc(decision),
                p.symbols[j],
                mode,
                int(group[i, j]),
                state.relative[slot, j],
                state.imbalance[slot, j],
                relative_volume[i, j],
                extra[slot, j, 1],
                state.funding[slot, j],
            ]
            for result in values:
                logs.append([*line, *result])
    print(month, len(logs), flush=True)
    return logs, [
        month,
        int(weak.sum()),
        int((weak & ~valid).sum()),
        tally["四组"],
        tally["四组无有效成交量"],
        tally["双条件"],
        tally["双条件无有效成交量"],
    ]


def analyze(rows):
    metrics = []
    base = SPEC["bootstrap_seed"]
    rng = np.random.default_rng(base)
    for first, last in SPEC["periods"]:
        begin, stop = timestamp(first), timestamp(last)
        days = (stop - begin) // 86400
        samples = rng.integers(0, days, (5000, (days + 27) // 28))
        resampled = ((samples[:, :, None] + np.arange(28)) % days).reshape(len(samples), -1)[:, :days]
        parts = defaultdict(list)
        for r in rows:
            if not first <= r[1] < last:
                continue
            parts[tuple(r[i] for i in (3, 4, 10, 11))].append(r)
        for key, subset in sorted(parts.items()):
            times = np.array([(timestamp(r[1]) - begin) // 86400 for r in subset])
            per = np.asarray([r[-1] for r in subset])
            by = np.bincount(times, weights=per, minlength=days)
            n = np.bincount(times, minlength=days)
            q = by[resampled].sum(1)
            count = n[resampled].sum(1)
            dist = q[count > 0] / count[count > 0]
            low, high = np.quantile(dist, [0.025, 0.975])
            by_symbol = Counter()
            for r in subset:
                by_symbol[r[2]] += r[-1]
            top = max(by_symbol, key=by_symbol.get)
            trimmed = np.asarray([r[-1] for r in subset if r[2] != top])
            fees = np.asarray([[r[k] * 1.0e4 / r[12] for k in (13, 14, 15)] for r in subset])
            assert np.isclose(per.mean(), fees[:, 0].mean() + fees[:, 1].mean() - fees[:, 2].mean())
            metrics.append(
                [
                    first,
                    last,
                    *key,
                    len(per),
                    len(set(times)),
                    len(by_symbol),
                    per.mean(),
                    float(np.median(per)),
                    float(np.mean(per > 0)),
                    *fees.mean(0),
                    low,
                    high,
                    top,
                    trimmed.mean() if len(trimmed) else None,
                    per.min(),
                    per.max(),
                ]
            )
    return metrics


def main():
    assert digest(HOME / "gate.json") == "194df646c429962105ad5c9875d99383c4ea633c1aca1bcefc140857c78ae470"
    tasks = month_edges(timestamp(SPEC["periods"][0][0]), timestamp(SPEC["periods"][1][1]))
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(examine, tasks))
    rows = sum([r[0] for r in result], [])
    write_csv(
        HOME / "counts.csv",
        ["月", "逆向合约时点", "未平仓量缺失", "四组事件", "成交受限", "双条件事件", "双条件受限"],
        [r[1] for r in result],
    )
    write_csv(
        HOME / "trades.csv",
        [
            "月",
            "开始",
            "合约",
            "范围",
            "组",
            "相对动量",
            "主动成交",
            "成交额比例",
            "持仓变化",
            "资金费",
            "小时",
            "情景",
            "原持仓额",
            "价格影响",
            "资金费影响",
            "费用",
            "增量",
            "增量基点",
        ],
        rows,
    )
    metrics = analyze(rows)
    write_csv(
        HOME / "summary.csv",
        [
            "开始",
            "结束",
            "范围",
            "分组",
            "小时",
            "情景",
            "样本",
            "天",
            "币种数",
            "平均增量基点",
            "中位数",
            "改善占比",
            "价格",
            "资金费",
            "成本",
            "95%下界",
            "95%上界",
            "最大贡献币",
            "去除此币",
            "最差",
            "最好",
        ],
        metrics,
    )
    assert len(metrics) == 90
    for r in metrics:
        if r[2] == "双条件" and r[4] == SPEC["interval"] and r[5] == "常规":
            print(r[:10], r[15:19])
    print(len(tasks), len(rows), len(metrics))


if __name__ == "__main__":
    main()
