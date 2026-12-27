from __future__ import annotations
import math
import numpy as np


def rebalance_targets(weights, previous, turnover, listed, scores, limit, method):
    if type(method) is not int or not 0 <= method <= 4:
        raise ValueError("未知调仓方式")
    if not 0 < limit < math.inf or weights.ndim != 1 or not weights.size:
        raise ValueError("资金或合约列表无效")
    if (
        any(x.shape != weights.shape for x in (previous, turnover, listed, scores))
        or listed.dtype != np.bool_
    ):
        raise ValueError("合约数量不一致")
    if any(not np.isfinite(x).all() for x in (weights, previous, turnover)) or np.any(turnover < 0):
        raise ValueError("成交额、仓位或权重缺失")
    if abs(np.sum(weights)) > 1.0e-9 or np.sum(abs(weights)) > 1.0000001 or abs(weights).max() > 0.2500001:
        raise ValueError("需要等额多空方案")
    cap = np.where(listed, np.minimum(0.0025 * turnover, limit * 0.25), 0.0)
    raw = weights * limit
    clipped = np.clip(raw, -cap, cap)
    gap = float(math.fsum(clipped))
    if method == 0 or abs(gap) < 1.0e-7:
        return weights.copy(), gap, gap
    side = math.copysign(1.0, gap)
    over = side * clipped > 0.0
    remaining = abs(gap)
    if method in (1, 2):
        sizes = abs(clipped[over])
        available = max(0.0, math.fsum(sizes) - remaining)
        fixed = (
            np.minimum(sizes, np.maximum(0.0, side * previous[over])) if method == 2 else np.zeros_like(sizes)
        )
        total = math.fsum(fixed)
        if total > available:
            matched = fixed * (available / total)
        else:
            extras = sizes - fixed
            matched = fixed + extras * min(1.0, (available - total) / max(1.0e-10, math.fsum(extras)))
        clipped[over] = side * matched
    else:
        reference = -side * scores if method == 3 else turnover
        choices = np.flatnonzero(listed & (weights == 0.0) & np.isfinite(reference) & (cap > 0))
        for j in choices[np.argsort(-reference[choices], kind="stable")]:
            addition = min(remaining, cap[j])
            clipped[j] = -side * addition
            remaining -= addition
            if remaining < 1.0e-8:
                break
    adjusted = clipped / limit
    final = math.fsum(clipped)
    if (
        abs(final) > abs(gap) + 1.0e-6
        or abs(adjusted).sum() > 1.0000001
        or (abs(clipped) > cap + 1.0e-7).any()
    ):
        raise ValueError("调整后超出成交能力或资金上限")
    return adjusted, gap, final


from sim.basket import utc, timestamp
from sim.rate_audit import write_csv, estimate
from sim.rate_fit import sample, month_edges
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.position_signals import load
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pace_study import PROGRAMS, approved_model, compile_grid
from matched_fills import Shortfall
from reserved_factors import Windowed
from tape_correction import selected, prices as early_prices
from reviewed_prices import restored
from earlier_model import verify
from neutral_complete import DB
from assemble import ARCHIVE
from without_lab import POOL
from minute_table import OUT
import csv, sys

HOME = OUT / "neutral-cap"
RULE = "5d292001ff1c0234f18ddb8d22f80fdbac2e1c952d28a60c6401018a778f9eb2"
FAMILIES = ("positions-6h", "relative-ratio-buffer")
SAMPLES = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))


def anchor(year, omit, name):
    folder = OUT / "ranking-pace" / (f"{year}-no-lab" if omit else str(year))
    proof = read(folder / "proof.json")
    assert all(digest(folder / file) == h for file, h in proof["files"].items())
    with (folder / "annual.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    daily = np.load(folder / "pnl.npz", allow_pickle=False)["values"]
    sample = {
        (int(r[2]), int(r[3])): (daily[i], float(r[7]), int(r[14]))
        for i, r in enumerate(rows)
        if r[1] == name
    }
    assert len(sample) == 18
    return sample


def trace_neutral(
    view, model, begin, end, decisions, scheduled_weights, reprice, phase, balance, method, scores, record
):
    if type(phase) is not int or phase < 0:
        raise ValueError("月初推迟时间必须是非负整数小时")
    unit = model["capital"]
    cost = model["scenario"]["costs"]
    capital = balance
    rows = []
    trades = []
    contributions = {}
    for lo, hi in month_edges(begin, end):
        assert (lo, hi) == (begin, end)
        p = view.panel
        before = 40 * 24
        if before + phase >= len(p.time):
            raise ValueError("首笔交易已超过月度评估区间")
        assert len(scheduled_weights) == len(p.time) - before and decisions.shape == p.close.shape
        increments = np.broadcast_to(p.ticks, p.open.shape)
        previous = p.close[before - 1]
        held = np.zeros(len(p.symbols))
        reserve = np.zeros_like(held)
        for k, ts in enumerate(p.time[before:]):
            i = before + k
            op, close = p.open[i], p.close[i]
            tick = increments[i]
            cutoff = i - 1 - model["lag_hours"]
            volume = view.volume[cutoff]
            funding = held * p.funding[i]
            prior = held * (op - previous) + reserve - funding
            available = max(0.0, capital)
            limit = 0.98 * (available if model.get("reinvest") else min(available, unit))
            valid = view.live[i]
            q = held.copy()
            amounts = held * previous
            gross = np.sum(abs(amounts))
            scheduled = bool(scheduled_weights[k])
            pre = post = 0.0
            if scheduled or gross > available:
                w = decisions[cutoff] if scheduled else amounts / gross
                if scheduled:
                    w, pre, post = rebalance_targets(
                        w, amounts, volume, valid, scores[cutoff], float(limit), method
                    )
                cap = np.minimum(volume * 0.0025, limit * 0.25)
                targets = np.clip(w * limit, -cap, cap)
                same = (amounts * targets > 0) & (abs(targets - amounts) < model["threshold"] * limit)
                targets[same] = amounts[same]
                targets[~valid] = 0.0
                scale = min(1.0, limit / max(1.0e-9, np.sum(abs(targets))))
                unchanged = (scale >= 1.0 - 1.0e-12) & (targets == amounts)
                targets *= scale
                q = np.sign(targets) * np.floor(abs(targets) / op / view.step + 1.0e-9) * view.step
                q[(abs(q) < view.minimum) | (abs(q) * op < view.min_amount)] = 0.0
                safe = abs(held) * op <= abs(targets) * (1 + min(model["threshold"], 0.01))
                q[unchanged & safe] = held[unchanged & safe]
            q[~valid] = 0.0
            diff = abs(q - held)
            increase = (q * held >= 0.0) & (abs(q) > abs(held))
            excluded = (diff < view.minimum - 1e-6 * view.step) | (increase & (diff * op < view.min_amount))
            q[excluded] = held[excluded]
            if np.any(abs(q - held) > view.step * 1.0e-7):
                q = reprice.assign(int(ts), view, i, limit, held, q)
            matrix = q * op
            record.append(
                (int(ts), int(scheduled), pre, post, float(math.fsum(matrix)), float(math.fsum(abs(matrix))))
            )
            trade = (q - held) * op
            fee = estimate(abs(trade), op, volume, tick, cost) + abs(trade) * 0.002 * (~valid)
            reserve = estimate(abs(q) * close, close, volume, tick, cost)
            if reprice is not None:
                for j in np.flatnonzero(abs(trade) > 1.0e-7):
                    fee[j] = reprice(
                        int(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(volume[j]),
                        float(fee[j]),
                        bool(valid[j]),
                    )
                if i + 1 == len(p.time):
                    for j in np.flatnonzero(q):
                        reserve[j] = reprice(
                            int(hi - 1),
                            p.symbols[j],
                            float(-q[j]),
                            float(close[j]),
                            float(volume[j]),
                            float(reserve[j]),
                            True,
                        )
            net = prior + q * (close - op) - fee - reserve
            capital += net.sum()
            if capital <= 0:
                raise Shortfall(f"可平仓净值耗尽 {utc(ts)}")
            assert not reprice.pending
            for j in np.flatnonzero(abs(trade) > 1.0e-7):
                trades.append(
                    [
                        utc(ts),
                        p.symbols[j],
                        float(q[j] - held[j]),
                        float(op[j]),
                        float(fee[j]),
                        float(volume[j]),
                        float(tick[j]),
                    ]
                )
            for s, v in zip(p.symbols, net):
                contributions[s] = contributions.get(s, 0.0) + float(v)
            rows.append(
                [
                    utc(ts),
                    float(net.sum()),
                    float(capital),
                    float(abs(q) @ close),
                    float(fee.sum()),
                    float(funding.sum()),
                    float(reserve.sum()),
                ]
            )
            held = q
            previous = close
        for j in np.flatnonzero(abs(held) > 0):
            trades.append(
                [
                    utc(hi - 1),
                    p.symbols[j],
                    float(-held[j]),
                    float(previous[j]),
                    float(reserve[j]),
                    float(volume[j]),
                    float(tick[j]),
                ]
            )
    return rows, trades, contributions


def measure(task):
    year, omit, name, tier = task
    cfg = PROGRAMS[name]
    prices = early_prices if year == 2023 else restored
    roots = selected()
    if omit:
        roots[year] = POOL
    model = approved_model(name)
    if tier == "pressure":
        cost = dict(model["scenario"]["costs"], slippage=2.0, commission=7.5)
        model = dict(model, scenario=dict(model["scenario"], costs=cost))
    start = timestamp(f"{year}-01-01")
    stop = min(timestamp(f"{year + 1}-01-01"), timestamp("2026-12-25"))
    source = (
        DB
        if year == 2026
        else OUT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    calendar = []
    prior = anchor(year, omit, name)
    for a, b in month_edges(start, stop):
        view, n = sample(roots[year], "20", a, b)
        old = load(ARCHIVE, view.panel).entries
        more = load(source, view.panel).entries
        common = np.isfinite(old) & np.isfinite(more)
        np.testing.assert_array_equal(old[common], more[common])
        x = np.where(np.isfinite(more), more, old)
        calendar.append((a, b, view, n, x[:, :, 3], x[:, :, 4]))
    results = []
    earnings = []
    instruments = []
    failures = []
    separated = []
    changes = []
    for phase in range(6):
        directions = []
        for a, b, view, n, large, all_ in calendar:
            desired, allowed, skips = compile_grid(large, all_, view, n, phase, model, cfg)
            directions.append((a, b, view, n, desired, allowed, large - all_))
        for lag in (0, 60, 180) if tier == "regular" else (180, 600):
            for method in range(5):
                key = [year, int(omit), name, tier, phase, lag, method]
                matcher = Windowed(lag, model["scenario"]["costs"], prices)
                matcher.ends = {utc(a)[:7]: b for a, b, *_ in directions}
                capital = model["capital"]
                records = []
                orders = []
                assets = defaultdict(float)
                history = []
                try:
                    for a, b, view, first, target, fire, rank in directions:
                        rows, trades, tally = trace_neutral(
                            view, model, a, b, target, fire, matcher, phase, capital, method, rank, history
                        )
                        assert len(rows) * 3600 == b - a
                        capital = rows[-1][2]
                        records.extend(rows)
                        orders.extend(trades)
                        for s, z in tally.items():
                            assets[s] += z
                except Shortfall as e:
                    failures.append([*key, str(e)])
                    continue
                h = np.asarray(history)
                net = np.array([q[1] for q in records])
                assert len(net) == len(h) == (stop - start) // 3600
                nav = 10000.0 + np.r_[0, net.cumsum()]
                dd = 100.0 * (1 - nav / np.maximum.accumulate(nav))
                assert (
                    nav.min() > 0
                    and abs(capital - nav[-1]) < 1.0e-6
                    and abs(net.sum() - math.fsum(assets.values())) < 1.0e-6
                )
                assert len(orders) == len(matcher.records) and matcher.tally["estimated"] == 0
                d = net.reshape(-1, 24).sum(1)
                if method == 0 and tier == "regular":
                    expected, loss, done = prior[phase, lag]
                    np.testing.assert_allclose(d, expected, rtol=0, atol=1.0e-6)
                    assert abs(dd.max() - loss) < 1.0e-6 and done == len(orders)
                revenue = math.fsum(row[4] for row in orders)
                paid = math.fsum(row[5] for row in records)
                nominal = math.fsum(abs(row[2] * row[3]) for row in orders)
                exposed = abs(h[:, 2]) > 1e-7
                selected_ = np.flatnonzero(exposed)
                for k in selected_:
                    changes.append([*key, utc(int(h[k, 0])), *h[k, 2:]])
                results.append(
                    [
                        *key,
                        len(net),
                        net.mean(),
                        net.sum(),
                        dd.max(),
                        d.min(),
                        revenue,
                        paid,
                        nominal,
                        h[:, 5].mean(),
                        abs(h[:, 4]).mean(),
                        abs(h[:, 4]).max(),
                        int(h[:, 1].sum()),
                        int(exposed.sum()),
                        abs(h[:, 2]).sum(),
                        abs(h[:, 3]).sum(),
                        len(orders),
                        matcher.tally["部分"],
                        matcher.tally["未成交"],
                    ]
                )
                earnings.append(net)
                instruments.extend([*key, s, val] for s, val in assets.items())
        print(year, omit, name, tier, phase, len(results), len(failures), flush=True)
    return results, earnings, instruments, failures, changes


def run(tier):
    policy = OUT / "neutral-cap.json"
    assert digest(policy) == RULE and all(digest(OUT / k) == v for k, v in read(policy)["sources"].items())
    stamp = verify()
    assert tier in ("regular", "pressure")
    tasks = [(y, omit, name, tier) for y, omit in SAMPLES for name in FAMILIES]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        blocks = list(pool.map(measure, tasks))
    folder = HOME / tier
    folder.mkdir(parents=True, exist_ok=True)
    labels = "年 排除LAB 策略 情景 启动 延迟 规则".split()
    resource = {}
    for y, omit in SAMPLES:
        indices = [i for i, r in enumerate(tasks) if r[0:2] == (y, omit)]
        scores, pnl, coins, error, details = [sum([blocks[i][k] for i in indices], []) for k in range(5)]
        assert len(scores) + len(error) == (180 if tier == "regular" else 120)
        prefix = f"{y}-{omit}-"
        for tag, extra, values in [
            (
                "performance",
                "小时 每小时 净收益 最大回撤 最差日 交易成本 资金费 调仓额 平均持仓 平均单边敞口 最高单边敞口 调仓次数 限制次数 限制前净偏差合计 原始限制后再平衡的偏差合计 成交数 部分成交 未成交",
                scores,
            ),
            ("coins", "合约 净收益", coins),
            ("errors", "原因", error),
            ("actions", "时间 原偏差 修订后偏差 最终净持仓 最终总持仓", details),
        ]:
            dest = folder / (prefix + tag + ".csv")
            assert all(len(row) == len(labels) + len(extra.split()) for row in values)
            write_csv(dest, labels + extra.split(), values)
            resource[dest.name] = digest(dest)
        series = folder / (prefix + "hourly.npz")
        np.savez_compressed(series, hourly=np.stack(pnl))
        resource[series.name] = digest(series)
        print(prefix, len(scores), len(error), len(details))
    frozen(folder / "report.json", dict(plan=RULE, data=stamp, parts=resource))


if __name__ == "__main__":
    run(sys.argv[1])
