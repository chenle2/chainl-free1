from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from microstructure.watch import atomic_json
from web.binance_feed import add_indicators
from .basket import Ledger, load_panel, metrics, scenario_for, timestamp
from .config import SimulationContext
from .engine import EpisodeRunner, ExecutionCosts
from .evaluate import Breakout


def replay_original(panel, start, scenario):
    first = int(panel.time.searchsorted(start))
    if first < 336 or panel.seconds != 3600:
        raise ValueError("需要至少 336 根小时线预热")
    size = panel.close.shape
    cash, turnover, exposure, carry, charges = [np.zeros(size) for _ in range(5)]
    fills = np.zeros(size, dtype=bool)
    costs = scenario.costs
    rate = (costs.commission + costs.slippage + costs.spread / 2) * 1.0e-4
    context = SimulationContext.live("1h", SimulationContext.offline().rules, None)
    reconciled = 0
    for j, name in enumerate(panel.symbols):
        frame = pd.DataFrame(
            dict(
                time=panel.time,
                open=panel.open[:, j],
                high=panel.high[:, j],
                low=panel.low[:, j],
                close=panel.close[:, j],
                tick_volume=panel.volume[:, j],
                taker_buy_volume=panel.buy[:, j],
            )
        )
        frame = add_indicators(frame, "1h")
        market = dict(source="binance", symbol=name, interval="1h")
        qty, entry_cash, balance, prev_nav = 0.0, 0.0, 0.0, 0.0
        run = None
        half = False
        for i in range(first, len(frame)):
            if run is None or run.done:
                run = EpisodeRunner(Breakout(market), str(i), use_ticks=False, costs=costs, context=context)
                run.begin(frame, i - 1)
                half = False
                entry_cash = balance
            carry[i, j] = qty * panel.funding[i, j]
            balance -= carry[i, j]
            entry_cash -= carry[i, j]
            run.feed(frame, i)
            if i == len(frame) - 1:
                run.finish_data_end()
            pos = run.state.position
            trades = []
            if pos:
                if not qty:
                    qty = (1 if pos.side == "buy" else -1) * scenario.notional / pos.entry
                    trades.append((qty, pos.entry))
                    fills[i, j] = True
                if pos.half_closed and not half:
                    half = True
                    qty *= 0.5
                    trades.append((-qty, pos.tp1))
                if run.done:
                    price = run.ep.steps[-1].get("extra", {}).get("exit", panel.close[i, j])
                    trades.append((-qty, price))
                    qty = 0.0
            for size_delta, price in trades:
                amount = size_delta * price
                turnover[i, j] += abs(amount)
                balance -= amount + abs(amount) * rate
            if run.done and pos:
                recorded = run.ep.net_R * run.state.risk * scenario.notional / pos.entry
                if not np.isclose(balance - entry_cash, recorded, rtol=1e-8, atol=1e-7):
                    raise ValueError(f"{name} {i} 收益核对失败 {balance - entry_cash} {recorded}")
                reconciled += 1
            exposure[i, j] = qty
            reserve = abs(qty) * panel.close[i, j] * rate
            charges[i, j] = turnover[i, j] * rate
            nav = balance + qty * panel.close[i, j] - reserve
            cash[i, j] = nav - prev_nav
            prev_nav = nav
    return Ledger(cash, fills, turnover, charges, carry, exposure), reconciled


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    args = cli.parse_args()
    panel = load_panel(args.state, "1h", args.start - 400 * 3600, args.end)
    scenario = scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    ledger, n = replay_original(panel, args.start, scenario)
    result = metrics(panel, ledger, scenario, args.start, args.end)
    result["episodes_reconciled"] = n
    result["hourly"] = ledger.change[400:].tolist()
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_symbol", "scenario", "hourly")}))


if __name__ == "__main__":
    main()
