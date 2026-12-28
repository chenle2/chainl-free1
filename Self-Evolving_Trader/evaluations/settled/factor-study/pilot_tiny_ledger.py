from __future__ import annotations
import sys
import math
from pathlib import Path
from dataclasses import dataclass, field, asdict
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.paper import executable
from sim.basket import utc
from pilot_public_book import sample, ROOT as QUOTES
from pilot_signal_freeze import ROOT, SPEC, NAMES
from pilot_realtime_tape import history, interval
from pilot_confirm_ticket import decision
from pressure_restart_bars import ROOT as SIGNAL

FEE = 0.00075
START = SPEC["建仓"]
STOP = SPEC["截止"]


@dataclass
class Position:
    name: str
    qty: float
    entry: float
    stop: float
    start: int
    step: float
    reason: str
    trigger: int


@dataclass
class Wallet:
    name: int
    cash: float
    frozen: bool
    original: float
    positions: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    payments: list = field(default_factory=list)
    curve: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    misses: list = field(default_factory=list)

    def transact(self, at, name, qty, price, action, expected):
        assert (
            abs(qty) > 0.0 and price > 0.0 and math.isfinite(price) and not (self.frozen and action == "开仓")
        )
        charge = abs(qty) * price * FEE
        earned = 0.0
        if action == "开仓":
            assert not self.positions.get(name) and len(self.positions) < 2 and abs(qty) * price <= 6.0
            self.positions[name] = Position(
                name, qty, price, float(expected["stop"]), at, float(expected["step"]), "", 0
            )
        else:
            pos = self.positions[name]
            assert pos.qty * qty < 0.0 and abs(qty) <= abs(pos.qty) + pos.step * 1.0e-7
            earned = -qty * (price - pos.entry)
            pos.qty += qty
            if abs(pos.qty) < pos.step * 1.0e-7:
                del self.positions[name]
        self.cash += earned - charge
        self.actions.append(
            dict(
                at=at,
                symbol=name,
                action=action,
                qty=qty,
                price=price,
                fee=charge,
                realized=earned,
                after=self.cash,
            )
        )

    def mark(self, at, prices, reason):
        gross = 0.0
        cost = 0.0
        net = 0.0
        for name, pos in self.positions.items():
            price, estimate = prices[name]
            assert math.isfinite(price) and price > 0.0 and math.isfinite(estimate)
            gross += abs(pos.qty) * price
            cost += estimate
            net += pos.qty * (price - pos.entry) - estimate
        nav = self.cash + net
        if nav <= self.original - SPEC["日内最大损失触发"]:
            self.frozen = True
            for pos in self.positions.values():
                if not pos.reason:
                    pos.reason = "日损停止"
                    pos.trigger = at
        self.curve.append(dict(at=at, cash=self.cash, net=nav, exposure=gross, reserve=cost, method=reason))

    def minutes(self, through):
        first, last = interval(through)
        data = history(through)
        for i, t in enumerate(range(first, last, 60)):
            if t % 3600 == 0:
                dues = read(SIGNAL / "events" / str(t) / "funding.json")
                assert dues["boundary"] == t
                for name, tick, rate, price in dues["rows"]:
                    if name not in self.positions:
                        continue
                    delta = self.positions[name].qty * rate * price
                    self.cash -= delta
                    self.payments.append(dict(symbol=name, at=tick // 1000, paid=delta))
            marked = {}
            for name in list(self.positions):
                p = self.positions[name]
                j = NAMES.index(name)
                bar = data["perp"][i, j]
                indicator = data["mark"][i, j]
                assert np.isfinite(indicator).all() and np.isfinite(bar).all()
                if p.reason and p.trigger <= t:
                    side = int(p.qty < 0.0)
                    volume = bar[4 + side]
                    qty = min(abs(p.qty), math.floor(0.01 * volume / p.step + 1.0e-9) * p.step)
                    if qty:
                        px = bar[6 + side] / volume
                        px *= 1.0004 if side else 0.9996
                        if p.reason == "止损":
                            px = max(px, p.stop) if side else min(px, p.stop)
                        self.transact(t + 60, name, -math.copysign(qty, p.qty), float(px), p.reason, {})
                        if name not in self.positions:
                            continue
                    else:
                        self.misses.append([t, name, "退出量不足"])
                if not p.reason and (
                    (p.qty > 0 and indicator[2] <= p.stop) or (p.qty < 0 and indicator[1] >= p.stop)
                ):
                    p.reason = "止损"
                    p.trigger = t + 60
                marked[name] = (float(indicator[3]), abs(p.qty) * float(indicator[3]) * (FEE + 0.0004))
            self.mark(t + 60, marked, "分钟标记")

    def snapshot(self, at, books, allocation):
        prices = {}
        exited = set()
        wanted = (
            {d["symbol"]: int(d["side"]) for d in allocation["wanted"]} if allocation is not None else None
        )
        for name in list(self.positions):
            p = self.positions[name]
            if name not in books:
                self.issues.append([at, name, "无平仓报价"])
                continue
            quote = books[name]
            bid = float(quote["bids"][0][0])
            ask = float(quote["asks"][0][0])
            try:
                exit_price = executable(quote, -p.qty, dict(commission=7.5, spread=4.0, slippage=2.0))
            except ValueError:
                self.issues.append([at, name, "盘口不足"])
                continue
            if wanted is not None and wanted.get(name, 0) * p.qty <= 0 and not p.reason:
                p.reason = "信号退出"
                p.trigger = at
            if p.reason and p.trigger <= at:
                self.transact(at, name, -p.qty, exit_price, p.reason, {})
                exited.add(name)
                continue
            mid = 0.5 * (bid + ask)
            prices[name] = (mid, p.qty * (mid - exit_price) + abs(p.qty) * exit_price * FEE)
        if len(prices) != len(self.positions):
            self.frozen = True
            return
        self.mark(at, prices, "交易前盘口")
        if allocation is not None and not self.frozen:
            for item in allocation["orders"]:
                name = item["symbol"]
                if name in self.positions or name in exited:
                    continue
                if len(self.positions) >= allocation["terms"][1]:
                    continue
                reserved = sum(abs(v.qty) * prices[n][0] for n, v in self.positions.items())
                if (
                    reserved + float(item["notional"]) > 12.0
                    or reserved + float(item["notional"]) > self.cash * 0.65
                ):
                    self.misses.append([at, name, "金额限制"])
                    continue
                q = int(item["side"]) * float(item["qty"])
                self.transact(at, name, q, float(item["entry"]), "开仓", item)
                depth = books[name]
                mid = 0.5 * (float(depth["bids"][0][0]) + float(depth["asks"][0][0]))
                exit_px = executable(depth, -q, dict(commission=7.5, spread=4.0, slippage=2.0))
                prices[name] = (mid, q * (mid - exit_px) + abs(q) * exit_px * FEE)
        self.mark(at, prices, "盘口结余")


def report(end, write):
    assert START <= end <= STOP and (end - START) % 900 == 0
    evidence = []
    accounts = [Wallet(i, 80.0, False, 80.0) for i in range(len(SPEC["条件"]))]
    for at in range(START, end + 1, 900):
        t = (at - 1) // 3600 * 3600
        if at > START:
            for account in accounts:
                account.minutes(at)
        event = sample(t, at, False)
        order_at = at == START or at == t + 900
        signal, auth = decision(t, False) if order_at else (None, None)
        books = {r["symbol"]: r["book"] for r in event["rows"] if r["venue"] == "perp" and r["timely"]}
        for i, account in enumerate(accounts):
            account.snapshot(at, books, signal["variants"][i] if signal else None)
        evidence.append(
            dict(
                time=at,
                market=digest(QUOTES / str(t) / f"books-{at}.json"),
                minutes=digest(ROOT / "minutes" / str(at) / "receipt.json"),
                signal=auth,
            )
        )
    values = []
    for wallet in accounts:
        balance = (
            wallet.original
            + sum(x["realized"] - x["fee"] for x in wallet.actions)
            - sum(x["paid"] for x in wallet.payments)
        )
        assert abs(balance - wallet.cash) < 1.0e-7
        assert all(v["net"] > 0.0 for v in wallet.curve)
        values.append(asdict(wallet))
    result = ROOT / "account" / f"{end}.json"
    body = dict(
        start=START, through=end, source=digest(Path(__file__)), records=evidence, accounts=values, paper=True
    )
    if write and not result.exists():
        frozen(result, body)
    prior = read(result)
    assert prior == body
    print("80 USDT实际盘口复算", utc(end), digest(result))
    print(
        [
            (a.name, len(a.actions), len(a.positions), round(a.curve[-1]["net"], 6), a.frozen, len(a.issues))
            for a in accounts
        ]
    )


if __name__ == "__main__":
    report(int(sys.argv[1]), True)
