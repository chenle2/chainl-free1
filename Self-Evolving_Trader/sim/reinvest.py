from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .basket import timestamp, utc
from .engine import ExecutionCosts
from .directional import hold
from .market_recovery import trigger
from .predicted import forecasts
from .rate_audit import write_csv
from .rate_fit import month_edges, sample, simulate
from .ridge_signal import prepare, protected


@dataclass
class Equity:
    cash: float
    high: float
    drawdown: float
    max_loss: float
    fees: float
    funding: float
    turnover: float
    exposure: float
    max_gross: float

    def append(self, result):
        net, _, costs, funding, _, turnover, peak, exposure = result
        if not np.isfinite(net).all() or peak > 1.000001:
            raise ValueError("持仓或现金核算异常")
        path = self.cash + net.cumsum()
        maximum = np.maximum.accumulate(np.r_[self.high, path])[1:]
        self.cash = float(path[-1])
        self.high = float(maximum[-1])
        self.drawdown = max(self.drawdown, float(np.max(1 - path / maximum)))
        self.max_loss = max(self.max_loss, float(np.max(maximum - path)))
        self.fees += costs
        self.funding += funding
        self.turnover += turnover
        self.exposure += exposure
        self.max_gross = max(self.max_gross, peak)


def model(name, data, first, lag, active):
    if name == "rate":
        return data.neutral, 48
    if name == "rate-short":
        return data.baskets["skew"], 6
    if name == "recovery-neutral":
        raw = hold(data.neutral, first, lag, 48)
    else:
        regime = {"ridge-mix": "mix", "ridge-short": "all", "recovery-mix": "mix", "recovery-short": "all"}[
            name
        ]
        params = dict(regime=regime, base="ridge", stride=6, switch=72, filter="squeeze")
        raw = protected(data, first, lag, params)
    if name.startswith("recovery-"):
        raw = np.where(hold(active, first, lag, 6), 1 / raw.shape[1], raw)
    return raw, 6


def evaluate(roots, cache, start, end, principal, caps, groups, costs, epochs, loss, duration, lag):
    first = min(start)
    states = {}
    for left, right in month_edges(first, end):
        period = utc(left)[:7]
        market, index = sample(roots[int(period[:4])], "20", left, right)
        data = prepare(market.panel, forecasts(cache, period, market.panel, index))
        current = [t for t in start if t <= left]
        active = trigger(market.panel, 24, loss, duration)
        for label in groups:
            for offset in range(epochs[label]):
                weights, step = model(label, data, index + offset, lag, active)
                for tag, cap, begin in product(costs, caps, current):
                    key = (begin, label, offset, cap, tag)
                    if key not in states:
                        states[key] = Equity(principal, principal, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    position = states[key]
                    if position.cash <= 0:
                        continue
                    outcome = simulate(
                        market,
                        weights,
                        index + offset,
                        step,
                        position.cash,
                        principal * cap if cap else np.inf,
                        costs[tag],
                        lag,
                        0.005,
                    )
                    position.append(outcome)
        print(period, len(states), flush=True)
    rows = []
    for (begin, name, offset, cap, case), state in sorted(states.items()):
        hours = (end - begin) // 3600
        rows.append(
            [
                utc(begin),
                utc(end),
                name,
                offset,
                cap * principal if cap else "净值",
                case,
                principal,
                hours,
                state.cash,
                (state.cash - principal) / hours,
                state.drawdown * 100,
                state.max_loss,
                state.fees,
                state.funding,
                state.exposure / hours,
                state.turnover,
                state.max_gross,
            ]
        )
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--forecasts", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, nargs="+", required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--capital", type=float, default=10000.0)
    cli.add_argument("--caps", type=float, nargs="+", default=[1.0, 2.0, 4.0, 0.0])
    cli.add_argument("--groups", nargs="+", default=["rate", "rate-short", "ridge-mix", "ridge-short"])
    cli.add_argument("--log-loss", type=float, default=0.08)
    cli.add_argument("--duration", type=int, default=72)
    cli.add_argument("--lag", type=int, choices=[1, 2], default=1)
    args = cli.parse_args()
    roots = {int(year): Path(folder) for year, folder in args.market}
    scenarios = {"standard": ExecutionCosts(4.0, 1.0, 5.0), "stress": ExecutionCosts(10.0, 3.0, 5.0)}
    epochs = {"rate": 48, "rate-short": 6, "ridge-short": 72, "ridge-mix": 144}
    epochs.update({"recovery-neutral": 48, "recovery-short": 72, "recovery-mix": 144})
    if set(args.groups).difference(epochs) or min(args.caps) < 0 or args.capital <= 0:
        cli.error("账户或资金参数无效")
    if len(set(args.start)) != len(args.start) or any(t >= args.end for t in args.start):
        cli.error("起始日期重复或超出范围")
    records = evaluate(
        roots,
        args.forecasts,
        args.start,
        args.end,
        args.capital,
        args.caps,
        args.groups,
        scenarios,
        epochs,
        args.log_loss,
        args.duration,
        args.lag,
    )
    write_csv(
        args.output,
        [
            "起点 UTC",
            "终点 UTC",
            "账户",
            "启动偏移小时",
            "名义资金上限",
            "成本情景",
            "本金",
            "自然小时",
            "最终净值",
            "每小时净收益",
            "最大回撤 %",
            "最大回撤 USDT",
            "交易成本",
            "资金费净支出",
            "平均持仓金额",
            "总成交额",
            "调仓持仓净值比上限",
        ],
        records,
    )


if __name__ == "__main__":
    main()
