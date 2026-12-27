from __future__ import annotations
from collections import defaultdict
import csv
import sys
import re
import numpy as np
from rollover_trial import source, continuity, policy, PLAN, STORE
from pressure_price import prices
from sim.execution_prices import Pricing
from sim.rate_audit import trace_offset, write_csv
from sim.group_ledger import frozen
from sim.basket import timestamp
from assemble import ROOT
from weekday_orders import keep, DEST


def controls(omit):
    src = "yearless3" if omit else "yentry-year6"
    with (ROOT / (src + ".csv")).open(encoding="utf-8-sig") as f:
        return {(r[0], r[1], int(r[3])): float(r[9]) for r in list(csv.reader(f))[1:] if r[2] == "0"}


def verify(tag):
    assert re.fullmatch(r"yearroll[1-9][0-9]*", tag)
    market = prices(timestamp("2026-01-01"), 900)
    needs = defaultdict(dict)
    rows = []
    changes = []
    for omit in (False, True):
        estimates = controls(omit)
        for name in PLAN["models"]:
            roots, model, months, together, a, b = source(2026, omit, name)
            signals = policy(months, name, 0, 1)
            for cap in ("固定", "复投"):
                config = dict(model, reinvest=cap == "复投")
                for lag in (0, 60, 180):
                    items = []
                    for active in (False, True):
                        cost = Pricing(market, model["scenario"]["costs"], lag, 20.0)
                        if active:
                            path, trades, coins, carried, boundaries, worst = continuity(
                                roots, config, a, b, signals, cost, 0, together
                            )
                            assert worst > 0
                        else:
                            path, trades, coins = trace_offset(roots, config, a, b, signals, None, cost, 0)
                        assert len(path) == 8592 and len(trades) == len(cost.records)
                        net = np.array([v[1] for v in path])
                        assert abs(sum(coins.values()) - net.sum()) < 1.0e-6
                        if not active:
                            assert not cost.missing
                            reference = estimates[name, cap, lag]
                            assert abs(float(net.sum()) - reference) < 1.0e-6, (
                                name,
                                cap,
                                lag,
                                net.sum(),
                                reference,
                            )
                        for stamp, symbol, size, ref in cost.missing:
                            keep(needs, stamp, symbol, size, ref, name)
                        nav = 10000.0 + np.r_[0.0, net.cumsum()]
                        dd = 1.0 - nav / np.maximum.accumulate(nav)
                        fills = sum(float(tr[4]) for tr in trades)
                        paid = sum(r[5] for r in path)
                        assert nav.min() > 0
                        recorded = np.array([net.sum(), dd.max(), len(trades), fills, paid])
                        items.append(recorded)
                        counts = [
                            cost.counts[k] for k in ("book", "tape", "extended", "estimated", "expired")
                        ]
                        assert sum(counts) == len(trades)
                        rows.append([int(omit), name, cap, lag, int(active), *recorded, *counts])
                    before, after = items
                    gain, risk, orders, fees, funding = after - before
                    changes.append(
                        [
                            int(omit),
                            name,
                            cap,
                            lag,
                            len(carried),
                            before[0] / 8592,
                            after[0] / 8592,
                            gain / 8592,
                            gain,
                            gain + fees + funding,
                            -fees,
                            -funding,
                            int(-orders),
                            risk,
                            len(cost.missing),
                        ]
                    )
            print(omit, name[:14], len(rows), len(needs), flush=True)
    frozen(DEST / (tag + "-requests.json"), {k: list(v.values()) for k, v in needs.items()})
    columns = ["移除LAB", "模型", "规模", "延迟"]
    write_csv(
        STORE / (tag + "-pricing.csv"),
        [
            *columns,
            "续持",
            "净收益",
            "回撤",
            "成交数",
            "交易成本",
            "资金费支出",
            "盘口",
            "成交带",
            "延迟",
            "估算",
            "到期",
        ],
        rows,
    )
    write_csv(
        STORE / (tag + ".csv"),
        [
            *columns,
            "保留次数",
            "原每小时",
            "续持每小时",
            "时均变化",
            "净增益",
            "价格影响",
            "交易成本节省",
            "资金费节省",
            "减少委托",
            "回撤变化",
            "未匹配",
        ],
        changes,
    )
    print(len(rows), len(changes), len(needs), sum(v[-1] for v in changes))


if __name__ == "__main__":
    verify(sys.argv[1])
