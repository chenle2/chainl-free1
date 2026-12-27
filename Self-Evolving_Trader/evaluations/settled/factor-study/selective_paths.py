from __future__ import annotations
from pathlib import Path
import math
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import gc
import numpy as np
from sim.market_state import signals
from sim.group_ledger import frozen
from sim.rate_audit import write_csv, estimate
from sim.regime_observation import digest
from paired_engine import GROUPS, history, planned, config
from breadth_memory import CASES, SPLIT, broker_for, month_table, Shortfall
from expiry_signal import candidate
from short_target import NAMES, KEY, TITLES, HOME, select, check
from winner_orders import path
from review_duration import costs

PREFIX = "年 递补 情景 策略 启动 延迟"
LABELS = "小时 净收益 每小时 回撤 最差日 最差小时 成本 资金费 成交数 部分成交 未成交 总换手 平均持仓 触发数 提交数 实际调仓数 减仓额"
EVENT_KEYS = "时间 至下次调仓时长 目标币 分组号 实际小时 计划定向 计划分散 成交定向 成交分散 金额差率 金额可比 基准 定向增量 分散增量 相对分散 相对持仓定向价格影响 成本影响 资金费影响 预计平仓支出影响 持仓差"
TIMING = ("首小时", "到计划时点", "下一次调仓后")


def snapshot(v):
    p = v.panel
    context = signals(p, np.full((*p.open.shape, 4), np.nan))
    fields = {k: context.matrix[:, j] for j, k in enumerate(context.labels)}
    valid = v.live & (p.volume > 0)
    coverage = np.lib.stride_tricks.sliding_window_view(valid, 7, axis=0).all(axis=(1, 2))
    return fields, context, coverage


class Trigger:
    def __init__(self, v, on, state, arm):
        self.view = v
        self.active = on
        self.fields, self.context, self.coverage = state
        self.arm = arm
        self.current = None
        self.handled = False
        self.found = False
        self.isolated = {}
        self.hits = []
        self.wanted = []

    def __call__(self, k, q, history, pnl):
        if self.active[k]:
            self.current = k
            self.handled = self.found = False
            return None
        if self.current is None or self.handled:
            return None
        i = 958 + k
        if not self.coverage[i - 6]:
            return None
        v = self.view
        p = v.panel
        price = p.close[i]
        if q @ price >= -3500.0:
            return None
        trend = self.fields["market_6"][i]
        aggression = self.fields["aggression"][i]
        breadth = self.fields["breadth_6"][i] + 0.5
        risk = self.fields["relative_risk"][i]
        if not candidate(-1, trend, breadth, aggression, risk):
            return None
        now = int(p.time[i + 2])
        self.hits.append(now)
        if self.arm == 0 and self.found:
            return None
        r = self.context.relative[i]
        flow = self.context.imbalance[i]
        primary = 3 if self.arm in (0, 4) else self.arm
        target = select(q, price, r, flow, v.step, v.minimum, primary)
        changed = np.abs(target - q) > v.step * 1.0e-7
        if not changed.any():
            return None
        instruments = tuple(p.symbols[z] for z in np.flatnonzero(changed))
        if self.arm == 0:
            companion = select(q, price, r, flow, v.step, v.minimum, 4)
            assert all(q[s] < 0 for s in np.flatnonzero(changed))
            self.isolated[k] = (target, companion, instruments)
            self.found = True
            return None
        if self.arm == 4:
            target = select(q, price, r, flow, v.step, v.minimum, 4)
        self.handled = True
        self.wanted.append(
            [now, int(p.time[960 + self.current]), ",".join(instruments), float(np.abs(target - q) @ price)]
        )
        return self.arm, target


def single(model, lag, quotes, month, baseline, k, prepared):
    a, b, v, w, on = month
    p = v.panel
    first = k + 960
    cost = model["scenario"]["costs"]
    point, distributed, symbols = prepared
    rows, holdings = baseline[0], baseline[3]
    previous = holdings[k - 1]
    opening = rows[k - 1][2]
    tick = np.broadcast_to(p.ticks, p.open.shape)[first - 1]
    px = p.close[first - 1]
    reserve = estimate(abs(previous) * px, px, v.volume[first - 3], tick, cost)
    assert abs(reserve.sum() - rows[k - 1][6]) < 1.0e-6
    later = np.flatnonzero(on[k + 1 :])
    valid = len(later) > 0
    length = 1 + int(later[0]) if valid else len(on) - k
    n = length + int(valid)
    end = k + n
    assert end <= len(on) and not on[k]
    base = costs(v, rows[k:end], holdings[k:end], previous, reserve.sum(), k).cumsum(0)
    values = []
    positions = []
    sizes = []
    intended = []
    for arm, chosen in ((3, point), (4, distributed)):
        prices = broker_for(lag, model, quotes, [month])
        prices.steps = dict(zip(p.symbols, v.step, strict=True))

        def request(offset, held, units, incomes):
            return (arm, chosen) if k == offset else None

        ledger, _, _, units, _, _, changes = path(
            v, model, a, b, w, on, prices, opening, k, end, previous, reserve, request
        )
        assert len(changes) == 1
        result = costs(v, ledger, units, previous, reserve.sum(), k).cumsum(0)
        sizes.append(changes[0][5])
        intended.append(changes[0][3])
        assert changes[0][4] < 1.0e-7 or changes[0][2]
        positions.append(units)
        values.append(result)
    gap = abs(sizes[0] - sizes[1]) / max(sizes[0], 1.0e-8)
    comparable = gap <= 0.01 and min(sizes) > 1.0e-8
    outcomes = []
    for order, h in enumerate((1, length, n)):
        if not valid and order == 2:
            continue
        i = h - 1
        delta = values[0][i] - base[i]
        contrast = values[1][i] - base[i]
        different = float(abs(positions[0][i] - holdings[k + i]) @ p.close[first + i])
        outcomes.append(
            [
                int(p.time[first]),
                length,
                ",".join(symbols),
                order,
                h,
                *intended,
                *sizes,
                gap,
                int(comparable),
                base[i, 4],
                delta[4],
                contrast[4],
                delta[4] - contrast[4],
                *delta[:4],
                different,
            ]
        )
    return outcomes


def simulate(profile, calendar, lag, quotes, fields, arm):
    balance = 10000.0
    fees = turnover = 0.0
    records = []
    prices = broker_for(lag, profile, quotes, calendar)
    eligible = placed = count = 0
    ledger = []
    paired = []
    for month in calendar:
        a, b, v, w, on = month
        orders = Trigger(v, on, fields[a], arm)
        zero = np.zeros(len(v.panel.symbols))
        run = path(v, profile, a, b, w, on, prices, balance, 0, len(on), zero, zero, orders)
        rows, trades, _, positions, _, _, results = run
        balance = rows[-1][2]
        ledger.extend(rows)
        fees += math.fsum(t[4] for t in trades)
        turnover += math.fsum(abs(t[2] * t[3]) for t in trades)
        count += len(trades)
        eligible += len(orders.hits)
        placed += len(orders.wanted)
        for first, second in zip(orders.wanted, results, strict=True):
            assert first[0] == second[0] and second[1] == arm
            records.append([*first, *second[2:]])
        if not arm:
            for k, spec in orders.isolated.items():
                paired.extend(single(profile, lag, quotes, month, run, k, spec))
    net = np.array([row[1] for row in ledger])
    nav = 10000.0 + np.r_[0.0, net.cumsum()]
    assert count == len(prices.records) and abs(balance - nav[-1]) < 1.0e-6
    draw = 100.0 * (1.0 - nav / np.maximum.accumulate(nav)).max()
    complete = [z for z in records if not z[4] and z[-1] > 0]
    stats = [
        len(net),
        net.sum(),
        net.mean(),
        draw,
        net.reshape(-1, 24).sum(1).min(),
        net.min(),
        fees,
        math.fsum(row[5] for row in ledger),
        count,
        prices.tally["部分"],
        prices.tally["未成交"],
        turnover,
        math.fsum(r[3] for r in ledger) / len(ledger),
        eligible,
        placed,
        len(complete),
        sum(r[6] + r[7] for r in complete),
    ]
    assert len(stats) == len(LABELS.split())
    return net, stats, records, paired


def batch(work):
    y, o, tier, test = work
    reference = history(y, o, tier, tuple(NAMES))
    features = {a: snapshot(v) for a, b, v, n, *_ in reference.months}
    result = []
    curves = []
    transactions = []
    skipped = []
    signals = []
    controls = []
    for name in NAMES:
        index = GROUPS.index(name)
        profile = config(name, tier)
        for phase in range(6):
            calendar = planned(
                reference.months,
                phase,
                reference.proposal["targets"][:, index],
                reference.proposal["seen"][:, index],
            )
            for lag in SPLIT[tier]:
                base = [y, o, tier, name, phase, lag]
                expected, n, paid, version = reference.reference[name, phase, lag]
                for arm, label in enumerate(TITLES):
                    try:
                        net, stats, actions, isolated = simulate(
                            profile, calendar, lag, reference.quotes, features, arm
                        )
                    except Shortfall as err:
                        if not arm:
                            raise
                        skipped.append([*base, arm, str(err)])
                        continue
                    if arm == 0:
                        np.testing.assert_allclose(net, expected, rtol=0, atol=1e-6)
                        assert n == stats[8] and abs(paid - stats[6]) < 1e-6
                        controls.append(
                            [*base, float(abs(net - expected).max()), paid - stats[6], n, version]
                        )
                    result.append([*base, arm, label, *stats])
                    curves.append(net)
                    transactions.extend([*base, arm, *r] for r in actions)
                    signals.extend([*base, *r] for r in isolated)
                if test:
                    break
            if test:
                break
            print(y, o, tier, name, phase, len(result), len(signals), len(skipped), flush=True)
    if test:
        return (y, tier, len(result), len(transactions), len(signals), len(skipped))
    folder = HOME / f"{tier}-{y}-{o}"
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for file, cols, rows in (
        ("control", PREFIX + " 净值误差 成本差 成交数 来源", controls),
        (
            "orders",
            PREFIX + " 版本 时间 周期起点 目标合约 预计减少 强制调整 计划额 减少多头 减少空头 成交笔数",
            transactions,
        ),
        ("isolated", PREFIX + " " + EVENT_KEYS, signals),
        ("paths", PREFIX + " 版本 名称 " + LABELS, result),
        ("failed", PREFIX + " 版本 错误", skipped),
    ):
        target = folder / (file + ".csv")
        labels = cols.split()
        assert all(len(r) == len(labels) for r in rows), (file, len(labels), len(rows[0]))
        write_csv(target, labels, rows)
        files[target.name] = digest(target)
    series = folder / "series.npz"
    if series.exists():
        with np.load(series, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(curves), rtol=0, atol=1e-7)
    else:
        np.savez_compressed(series, net=np.stack(curves))
    files[series.name] = digest(series)
    assert len(result) + len(skipped) == len(SPLIT[tier]) * 6 * len(NAMES) * len(TITLES)
    frozen(
        folder / "manifest.json",
        dict(
            source=KEY,
            program=digest(Path(__file__)),
            algorithm=digest(Path(__file__).with_name("short_target.py")),
            files=files,
            n=len(result),
            missing=len(skipped),
        ),
    )
    reference.quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return y, o, tier, len(result), len(signals), len(skipped)


def main(n, stage):
    check()
    assert n in range(1, 7) and stage in ("test", "full")
    if stage == "test":
        for task in ((2024, 0, "regular", True), (2026, 0, "pressure", True)):
            print(batch(task), flush=True)
        return
    jobs = [(y, o, tier, False) for y, o in CASES for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(batch, jobs))
    print(sum(r[3] for r in records), sum(r[4] for r in records), sum(r[5] for r in records))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
