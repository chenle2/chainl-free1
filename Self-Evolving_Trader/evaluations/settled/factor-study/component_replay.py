from __future__ import annotations
import math, sys, csv
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from math import gcd
from sim.basket import timestamp, utc
from sim.signals import changes
from sim.directional import hold
from sim.neutral_share import validate
from sim.portfolio_policy import net_weights, finalize
from sim.entry_confirmation import EntryRanking
from sim.direction_model import rotate
from sim.exposure_guard import constrain, limit_reversal, short_exposure
from sim.market_recovery import apply, reduce_shorts
from sim.ridge_signal import protected
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from signal_recovery import derive, regenerate
from ordered_annual import configure, NAMES, PROGRAMS
from indexed_execution import Indexed
from matched_fills import trace_matched, Shortfall
from minute_table import OUT


def mixed_allocation(panel, neutral, scores_from, first, lag, leg):
    spacing = validate(leg, first, lag)
    if neutral.shape != panel.open.shape or first - lag > len(neutral):
        raise ValueError("多空信号与行情窗口未对齐")
    params = leg["adaptive"]
    history, horizon = params["hours"], leg["stride"]
    close = np.arange(horizon + lag, len(neutral))
    opened = close + 1 - horizon
    funding = np.cumsum(panel.funding, axis=0)
    # 开仓当小时的资金费由调仓前的持仓承担。
    change = panel.close[close] - panel.open[opened] - (funding[close] - funding[opened])
    bounded = np.clip(change / panel.open[opened], -params["clip"], params["clip"])
    observed = np.zeros(len(neutral))
    observed[close] = (scores_from[opened - 1 - lag] * bounded).sum(axis=1) - params["cost_bps"] / 1e4
    average = changes(observed.cumsum(), history) / history
    if not np.isfinite(average).all():
        raise ValueError("多空组合的已结算样本缺失")
    fraction = leg["share"] * (1 + np.clip(average / params["sensitivity"], -1.0, 1.0))
    rows = np.arange(len(average))
    tick = rows - (rows - first + 1 + lag) % spacing
    weights = np.zeros_like(neutral, dtype=float)
    size = np.zeros(len(rows))
    scores = np.zeros(len(rows))
    for delay in range(0, horizon, spacing):
        sample = np.maximum(0, tick - delay)
        weights += neutral[sample] * fraction[sample, None]
        size += fraction[sample]
        scores += average[sample]
    n = horizon // spacing
    return weights / n, size[:, None] / n, scores / n, spacing


def mix_switched(panel, value, neutral, weights_source, first, lag, leg):
    fraction, total, score, cadence = mixed_allocation(panel, neutral, weights_source, first, lag, leg)
    return (
        net_weights((1 - total) * value, fraction),
        cadence,
        dict(neutral_share=float(total[-1, 0]), neutral_score=float(score[-1])),
    )


def apply_switch(panel, value, stride, first, lag, params, reference, short, neutral, weights_source):
    event = np.zeros(len(value), dtype=bool)
    weak = np.zeros(len(value), dtype=bool)
    if "market_recovery" in params:
        rule = params["market_recovery"]
        value, event = apply(panel, value, rule, first, lag)
        stride = gcd(stride, rule["check"])
    if "market_cycle" in params:
        policy = params["market_cycle"]
        if reference is None or reference.shape != panel.time.shape or not np.all(reference > 0):
            raise ValueError("缺少对齐的市场基准价格")
        price = panel.close[:, panel.symbols.index(policy["symbol"])]
        weak = hold(price < reference * (1 - policy["loss"]), first, lag, policy["check"])
        if short is None:
            raise ValueError("缺少趋势切换的空头组合")
        if policy.get("entry_confirmation"):
            if not isinstance(short, EntryRanking):
                raise ValueError("缺少入选复核所需的空头排名")
            short = short.select(first, lag)
        value = np.where(weak[:, None], hold(short, first, lag, policy["stride"]), value)
        event = event & ~weak
        stride = gcd(stride, policy["stride"], policy["check"])
    details = {}
    if "neutral" in params:
        leg = params["neutral"]
        if neutral is None or leg["stride"] < 1 or leg["mode"] != "both":
            raise ValueError("缺少多空配置或调仓周期有误")
        value, interval, details = mix_switched(panel, value, neutral, weights_source, first, lag, leg)
        stride = gcd(stride, interval)
    restricted = np.zeros_like(value, dtype=bool)
    if "short_guard" in params:
        shield = params["short_guard"]
        if "contract_loss" in shield:
            capped = limit_reversal(panel, value, first, lag, shield)
        else:
            limits = short_exposure(panel, shield["period"], shield["drop"], shield["maximum"])
            capped = constrain(value, limits, first, lag, shield["check"])
        restricted = capped > value
        value = capped
        stride = gcd(stride, shield["check"])
    before_selloff = value
    if "selloff" in params:
        rule = params["selloff"]
        trimmed = reduce_shorts(panel, value, rule, first, lag)
        restricted |= trimmed > value
        value = trimmed
        stride = gcd(stride, rule["check"])
    if "direction" in params:
        reference_weights = before_selloff if params["direction"].get("before_selloff") else value
        candidate, changed, score = rotate(reference_weights, params, first, lag)
        value = np.where(changed[:, None], candidate, value)
        details.update(direction_score=float(score[-1]), direction_long=bool(changed[-1]))
        restricted[changed] = False
        stride = gcd(stride, params["direction"]["config"]["stride"])
    return value, stride, event, weak, restricted, details


import numpy as np
from sim.volume_allocation import match_volume
from sim.basket import utc
from matched_fills import Shortfall, LIMIT
from ordered_exit import Scheduled


class Windowed(Scheduled):
    def assign(self, t, view, index, budget, held, goal):
        self.steps = dict(zip(view.panel.symbols, view.step, strict=True))
        series = self.quotes(utc(t)[:7])
        duration = min(LIMIT["entry"], (self.ends[utc(t)[:7]] - int(t) - 42 * 60 - self.lag) // 60)
        assert 1 <= duration <= LIMIT["entry"]
        fraction = LIMIT["participation"]
        names = view.panel.symbols
        shape = len(names), duration
        opening = np.ones(shape)
        qty = np.zeros((*shape, 2))
        amount = np.zeros_like(qty)
        prior = np.where(view.live[index], held, 0.0)
        assert (abs(goal[~view.live[index]]) < 1e-10).all()
        for j, coin in enumerate(names):
            if prior[j] == goal[j] == 0:
                continue
            item = series.markets[coin]
            first = (int(t) + self.lag - item.opening) // 60
            if first < 0 or first + duration > len(item.bars):
                raise Shortfall(f"{utc(t)} {coin} 缺分钟报价")
            cut = slice(first, first + duration)
            opening[j] = item.bars[cut, 0]
            qty[j] = item.quantity[cut]
            amount[j] = item.value[cut]
        fills, mean, offset, path, blocked = match_volume(
            prior,
            goal,
            view.step,
            view.minimum,
            view.min_amount,
            float(budget),
            0.25,
            fraction,
            opening,
            qty,
            amount,
        )
        fills = np.where(abs(fills - prior) < view.step * 1e-7, prior, fills)
        self.pending = {}
        for j in np.flatnonzero(abs(goal - prior) > view.step * 1.0e-7):
            requested = goal[j] - prior[j]
            turnover = fills[j] - prior[j]
            assert requested * turnover >= -1e-9 and abs(turnover) <= abs(requested) + 1.0e-6
            self.tally["requested"] += 1
            if abs(goal[j] - fills[j]) > 1e-6 * view.step[j]:
                reason = "部分" if offset[j] >= 0 else "未成交"
                self.tally[reason] += 1
                self.messages.append(
                    [
                        utc(t),
                        names[j],
                        prior[j],
                        goal[j],
                        fills[j],
                        turnover,
                        view.panel.open[index, j],
                        reason,
                        int(blocked[j]),
                    ]
                )
            if offset[j] >= 0:
                assert abs(path[j].sum() * view.step[j] - turnover) < 1e-6
                self.pending[names[j]] = mean[j], int(t) + self.lag + 60 * (int(offset[j]) + 1) - 1
        return fills


from dataclasses import replace

HOME = OUT / "components"
FIX = "7a755e9877bb0bcdd765dc176ae180bf731b7d4e1b33e57905badfad18a2e607"
CANONICAL = NAMES[1]
GROUP = CANONICAL.removeprefix("confirm-")


def allocation(mo, signal, phase, mask, lag):
    first = mo.initial + phase
    v = mo.view
    p = v.panel
    params = mo.models[GROUP]
    layer = mo.neutral[GROUP]
    branch = params["spec"]["members"][0]
    default = protected(mo.inputs, first, lag, branch)
    legs = tuple(signal if mask & choice else layer for choice in (1, 2, 4))
    current = apply_switch(
        p, default, branch["stride"], first, lag, params, mo.previous[GROUP], mo.alternative[GROUP], *legs[:2]
    )
    weights, interval = finalize(v, current, first, lag, params, mo.inputs, legs[2])[:2]
    if mask in (0, 7):
        check = mo if mask == 0 else replace(mo, neutral={GROUP: signal})
        g, h = check.plan(GROUP, phase, lag)
        assert h == interval == 6
        np.testing.assert_array_equal(weights, g)
    return p.symbols, weights, interval


def controls(year, flag, access):
    folder = OUT / f"{access}-{year}"
    receipt = read(folder / "proof.json")
    assert digest(folder / "daily.npz") == receipt["sources"]["daily.npz"]
    assert digest(folder / "results.csv") == receipt["sources"]["results.csv"]
    daily = np.load(folder / "daily.npz", allow_pickle=False)["values"]
    with (folder / "results.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    result = {}
    for j, r in enumerate(rows):
        if (r[1], r[2], r[5]) != (str(int(flag)), CANONICAL, "固定"):
            continue
        if r[3] in (PROGRAMS[0], PROGRAMS[3]):
            result[(0 if r[3] == PROGRAMS[0] else 7, int(r[4]), int(r[6]))] = (daily[j], r)
    assert len(result) == 36
    return result


def setup(year, flag):
    mode = "ordered" if year == 2026 else "expanded"
    current = controls(year, flag, mode)
    roots, model, months, first, last, quote = configure(year, flag, GROUP, 0, mode)
    regular = dict(model, reinvest=False)
    payload = {}
    for mo in months:
        items, _ = derive(mo.view, True)
        np.testing.assert_array_equal(mo.neutral[GROUP], items[0])
        payload[mo.start] = items[2]
    return roots, regular, months, first, last, quote, current, payload


def measure(task):
    year, flag, trial = task
    roots, regular, monthly, start, stop, quote, control, signals = setup(year, flag)
    unit = regular["capital"]
    outputs = []
    assets = []
    daily = []
    errors = []
    for phase in range(6):
        for arm in range(8):
            schedule = {mo.start: allocation(mo, signals[mo.start], phase, arm, 1) for mo in monthly}

            def plan(view, initial):
                symbols, forecast, cadence = schedule[int(view.panel.time[initial - phase])]
                assert view.panel.symbols == symbols and cadence == 6
                return forecast, cadence

            model = regular
            if trial == "pressure":
                prior = model["scenario"]["costs"]
                spec = dict(prior, commission=prior["commission"] * 1.5, slippage=prior["slippage"] * 2)
                model = dict(model, scenario=dict(model["scenario"], costs=spec))
            delays = (0, 60, 180) if trial == "regular" else (180, 600)
            for lag in delays:
                key = [year, int(flag), trial, phase, arm, lag]
                prices = Windowed(lag, model["scenario"]["costs"], quote)
                prices.ends = {utc(m.start)[:7]: m.end for m in monthly}
                try:
                    ledger, trades, coins = trace_matched(roots, model, start, stop, plan, prices, phase)
                except Shortfall as e:
                    errors.append([*key, str(e)])
                    continue
                net = np.array([r[1] for r in ledger])
                assert len(net) == (stop - start) // 3600 and len(trades) == len(prices.records)
                by_day = net.reshape(-1, 24).sum(1)
                assert abs(math.fsum(coins.values()) - net.sum()) < 1.0e-6
                nav = unit + np.r_[0.0, net.cumsum()]
                drawdown = 1.0 - nav / np.maximum.accumulate(nav)
                assert nav.min() > 0 and prices.tally["estimated"] == 0
                if trial == "regular" and arm in (0, 7):
                    expected, summary = control[arm, phase, lag]
                    np.testing.assert_allclose(expected, by_day, rtol=0, atol=1.0e-6)
                    assert abs(float(summary[10]) - net.sum()) < 1.0e-6
                    assert abs(float(summary[11]) - 100 * drawdown.max()) < 1.0e-6
                    assert int(summary[15]) == len(trades)
                turnover = math.fsum(abs(r[2] * r[3]) for r in trades)
                fees = math.fsum(r[4] for r in trades)
                paid = math.fsum(r[5] for r in ledger)
                gross = math.fsum(r[3] for r in ledger) / len(ledger)
                missed = math.fsum(abs(r[3] - r[4]) * r[6] for r in prices.messages)
                outputs.append(
                    [
                        *key,
                        len(net),
                        net.mean(),
                        net.sum(),
                        100 * drawdown.max(),
                        net.min(),
                        by_day.min(),
                        turnover,
                        fees,
                        paid,
                        gross,
                        len(trades),
                        prices.tally["部分"],
                        prices.tally["未成交"],
                        missed,
                        prices.tally["expired"],
                        max((r[4] for r in prices.closing), default=0),
                    ]
                )
                assets.extend([*key, s, v] for s, v in coins.items())
                daily.append(by_day)
        print(year, flag, trial, phase, len(outputs), len(errors), flush=True)
    folder = HOME / f"{trial}-{year}-{int(flag)}"
    folder.mkdir(exist_ok=True)
    key = ["年", "剔除LAB", "情景", "启动", "因素", "延迟"]
    write_csv(
        folder / "table.csv",
        key
        + [
            "小时",
            "每小时",
            "净收益",
            "最大回撤",
            "最差小时",
            "最差日",
            "调仓额",
            "交易成本",
            "资金费",
            "平均持仓",
            "交易次数",
            "部分",
            "未成交",
            "未成交额",
            "到期",
            "最长平仓秒",
        ],
        outputs,
    )
    write_csv(folder / "coins.csv", key + ["合约", "净收益"], assets)
    write_csv(folder / "failed.csv", key + ["原因"], errors)
    np.savez_compressed(folder / "days.npz", pnl=np.stack(daily))
    frozen(
        folder / "verified.json",
        dict(
            criteria=FIX,
            rows=len(outputs),
            failed=len(errors),
            files={n: digest(folder / n) for n in ("table.csv", "coins.csv", "failed.csv", "days.npz")},
        ),
    )
    return len(outputs), len(errors), sum(x[16] for x in outputs)


def main(trial):
    assert trial in ("regular", "pressure")
    plan = OUT / "component-plan.json"
    assert digest(plan) == FIX and all(digest(OUT / k) == v for k, v in read(plan)["sources"].items())
    assert (
        digest(OUT / "component-stress.json")
        == "547323ca8d76a55e9561be5a1c820b487b1155a6a26f904a9e90236123bebcf5"
    )
    HOME.mkdir(exist_ok=True)
    cases = [(y, omit, trial) for y, omit in ((2024, False), (2025, False), (2026, False), (2026, True))]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(measure, cases))
    print(trial, rows)


if __name__ == "__main__":
    main(sys.argv[1])
