from __future__ import annotations
from dataclasses import dataclass, asdict, field
import math
from pathlib import Path
import sys
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pilot_arrival_quotes import ROOT, KEY, check, SPEC
from pilot_prompt_quotes import DEST as QUICK, quotes
from pilot_prompt_policy import allocate, number, down, up, D, BPS, ZERO, FEE, SLIP, CUT
from pilot_signal_freeze import sealed
from pilot_tiny_ledger import Wallet, Position, ROOT as PRIMARY
from pilot_public_book import ROOT as TAPE
from pilot_realtime_tape import history
from pressure_forward_market import NAMES

START = SPEC["时刻"][0]
END = SPEC["结束"]


def match(order, scale, row):
    symbol = order["symbol"]
    assert row["symbol"] == symbol and row["timely"] and row["venue"] == "perp"
    side = order["side"]
    quantity = number(order["qty"])
    limit = number(order["limit"])
    book = row["book"]
    bid = number(book["bids"][0][0])
    ask = number(book["asks"][0][0])
    mid = (bid + ask) / 2
    if not 0 < bid < ask or (ask - bid) * BPS > 20 * mid:
        return None, "价差过大"
    total = ZERO
    amount = ZERO
    pending = quantity
    for price, volume in book["asks" if side > 0 else "bids"]:
        if (number(price) - limit) * side > 0:
            break
        total += number(volume)
        take = min(pending, number(volume))
        pending -= take
        amount += take * number(price)
    if pending or total < quantity * 5:
        return None, "后续价量不满足限价"
    px = amount / quantity * (1 + side * SLIP)
    if (px - limit) * side > 0:
        return None, "计入滑点后超价"
    if min(px, mid) * quantity < number(order["minimum"]) or px * quantity > 6 * scale:
        return None, "金额超出上下限"
    tick = number(order["tick"])
    stop = (up if side > 0 else down)(px * (1 - side * CUT), tick)
    if min((px - stop) * side, (mid - stop) * side) <= 0:
        return None, "保护价失效"
    risk = quantity * (abs(px - stop) + px * FEE + stop * (FEE + SLIP))
    if scale > 1:
        risk += quantity * max(tick / 2, stop * D(".0002"))
    diff = (px - number(order["entry"])) * side * quantity
    return dict(
        symbol=symbol,
        qty=float(side * quantity),
        price=float(px),
        stop=float(stop),
        risk=float(risk),
        step=float(order["step"]),
        compare=float(diff),
        opened=row["opened"],
        received=row["received"],
        event=row["event"],
    ), None


def source(at):
    t = at - 900
    preview, proof, groups = check(t)
    freeze = read(sealed(t))
    terms = freeze["data"]["rules"]["perp"]["rules"]
    targets = preview["result"]["targets"]
    raw = read(QUICK / str(at) / "quote.json")
    names = sorted(r["symbol"] for r in raw["quotes"])
    original = quotes(raw["quotes"], at, names, preview["minutes"], preview["verified"])
    assert set(original) == set(preview["events"])
    for r in targets:
        assert abs(number(r["weight"])) <= D(".25000001")
    return preview, proof, groups, original, targets, terms


def prior_net(wallet, book):
    return sum(
        abs(p.qty) * 0.5 * (float(book[n]["bids"][0][0]) + float(book[n]["asks"][0][0]))
        for n, p in wallet.positions.items()
    )


@dataclass
class Account(Wallet):
    delay: int = field(kw_only=True)
    scale: int = field(kw_only=True)
    orders: list = field(kw_only=True)
    boundary_checks: list = field(kw_only=True)

    def reserve(self):
        amount = ZERO
        for p in self.positions.values():
            qty = abs(number(p.qty))
            stop = number(p.stop)
            amount += qty * (abs(number(p.entry) - stop) + stop * (FEE + SLIP))
        day = number(SPEC["触发"])
        return max(ZERO, min(day, number(self.cash) - number(self.original) + day) - amount)

    def risk(self, targets, quotes_now):
        blocked = []
        if self.issues or self.frozen:
            blocked.append("暂停新增")
        allowed = {x["symbol"]: x["side"] for x in targets}
        held = []
        gross = 0.0
        for n, p in self.positions.items():
            held.append(dict(name=n))
            if p.reason or allowed.get(n, 0) * p.qty <= 0:
                blocked.append("已有待退仓位")
            if n not in quotes_now:
                blocked.append("持仓缺少报价")
                continue
            market = quotes_now[n]["book"]
            mid = 0.5 * (float(market["bids"][0][0]) + float(market["asks"][0][0]))
            gross += abs(p.qty) * mid
            if (mid - p.stop) * p.qty <= 0:
                blocked.append("保护价待核对")
        return dict(
            held=held, blocked=blocked, budget=str(self.reserve()), exposure=str(gross), cash=str(self.cash)
        )

    def add(self, at, order):
        name = order["symbol"]
        entry = order["price"]
        units = order["qty"]
        assert not self.frozen and not self.issues and len(self.positions) < 2 and name not in self.positions
        assert 0.0 < abs(units) * entry <= 6.0 * self.scale and (entry - order["stop"]) * units > 0.0
        charge = abs(units) * entry * float(FEE)
        self.cash -= charge
        self.positions[name] = Position(name, units, entry, order["stop"], at, order["step"], "", 0)
        self.actions.append(
            dict(
                at=at,
                symbol=name,
                qty=units,
                price=entry,
                action="开仓",
                realized=0.0,
                fee=charge,
                after=self.cash,
                received=order["received"],
                mark=order["event"],
                slippage=order["compare"],
            )
        )

    def deploy(self, at, inputs):
        preview, proof, groups, first, targets, terms = inputs
        group, rows = groups[self.delay]
        books = {n: r["book"] for n, r in rows.items()}
        risk = self.risk(targets, first)
        if preview["unavailable"]:
            risk["blocked"].append("初始盘口不完整")
        proposal = allocate(self.scale, targets, terms, first, risk)
        if at == START and not preview["unavailable"]:
            assert proposal == preview["result"]["fresh"][self.scale - 1]
        self.orders.append(
            dict(
                time=at,
                source=proof["file"],
                issued=proof["published"],
                received=group["received"],
                risk=risk,
                proposal=proposal,
            )
        )
        self.snapshot(at, books, dict(wanted=targets, orders=[], terms=[0.06, 2, 0]))
        if self.issues or self.frozen or proposal["blocked"]:
            return
        if self.delay == 500 and any(
            group["opened"] - min(r[0], r[1]) > 2500 for r in preview["events"].values()
        ):
            self.misses.append([at, "全体", "下单前盘口已过期"])
            return
        guard = self.reserve()
        for request in proposal["orders"]:
            symbol = request["symbol"]
            if symbol not in rows:
                self.misses.append([at, symbol, "缺少后续报价"])
                continue
            fill, problem = match(request, self.scale, rows[symbol])
            if problem:
                self.misses.append([at, symbol, problem])
                continue
            price = fill["price"]
            gross = prior_net(self, books) + abs(fill["qty"]) * price
            if number(fill["risk"]) > guard or gross > min(12 * self.scale, self.cash * 0.65):
                self.misses.append([at, symbol, "剩余风险或持仓超限"])
                continue
            self.add(at, fill)
            guard -= number(fill["risk"])
        self.snapshot(at, books, None)

    def boundary(self, at):
        series = history(at)
        for name, p in self.positions.items():
            if p.start != at - 900:
                continue
            leg = series["mark"][0, NAMES.index(name)]
            adverse = leg[2] if p.qty > 0 else leg[1]
            reached = bool((adverse - p.stop) * p.qty <= 0.0)
            self.boundary_checks.append(
                dict(time=p.start, name=name, stop=p.stop, extreme=float(adverse), overlap=reached)
            )

    def finalize(self, at, books):
        if at == END:
            for p in self.positions.values():
                if not p.reason:
                    p.reason = "期末核对"
                    p.trigger = at
        self.snapshot(at, books, None)

    def review(self, at):
        total = (
            self.original
            + sum(a["realized"] - a["fee"] for a in self.actions)
            - sum(a["paid"] for a in self.payments)
        )
        assert abs(self.cash - total) < 1.0e-7 and all(c["net"] > 0.0 for c in self.curve)
        by_name = {}
        for a in self.actions:
            n = a["symbol"]
            by_name[n] = by_name.get(n, 0.0) + a["qty"]
            if a["action"] == "开仓":
                assert a["at"] * 1000 <= a["received"] < (a["at"] + 60) * 1000
                assert abs(a["qty"]) * a["price"] <= 6.0 * self.scale
                assert (
                    a["received"]
                    >= next(p["issued"] for p in self.orders if p["time"] == a["at"]) + self.delay
                )
            assert math.isclose(abs(a["qty"]) * a["price"] * float(FEE), a["fee"], abs_tol=1.0e-8)
        assert all(
            abs(q - (self.positions[k].qty if k in self.positions else 0.0)) < 1.0e-6
            for k, q in by_name.items()
        )
        if not self.issues:
            assert self.curve[-1]["at"] == at


def last_quotes(at):
    hour = (at - 1) // 3600 * 3600
    sheet = TAPE / str(hour) / f"books-{at}.json"
    current = read(sheet)
    assert current["at"] == at
    prices = {r["symbol"]: r["book"] for r in current["rows"] if r["venue"] == "perp" and r["timely"]}
    return prices, digest(sheet)


def report(end, write):
    assert START <= end <= END and (end - START) % 900 == 0
    wallets = []
    for delay in SPEC["延迟毫秒"]:
        for scale in SPEC["规模"]:
            wallets.append(
                Account(
                    len(wallets), 80.0, False, 80.0, delay=delay, scale=scale, orders=[], boundary_checks=[]
                )
            )
    records = []
    for at in range(START, end + 1, 900):
        record = dict(at=at)
        if at > START:
            folder = PRIMARY / "minutes" / str(at)
            record["minutes"] = digest(folder / "receipt.json")
            for w in wallets:
                w.boundary(at)
                w.minutes(at)
        if at in SPEC["时刻"]:
            evidence = source(at)
            record["published"] = evidence[1]
            record["timing"] = [digest(ROOT / str(at) / f"{k}.json") for k in SPEC["延迟毫秒"]]
            for w in wallets:
                w.deploy(at, evidence)
        else:
            quotes_now, record["quotes"] = last_quotes(at)
            for w in wallets:
                w.finalize(at, quotes_now)
        for w in wallets:
            w.review(at)
        records.append(record)
    file = ROOT / "ledger" / f"{end}.json"
    record = dict(
        paper=True,
        time=end,
        start=START,
        plan=KEY,
        source=digest(Path(__file__)),
        accounts=[asdict(w) for w in wallets],
        evidence=records,
    )
    if write:
        frozen(file, record)
    assert read(file) == record
    print("时序账本", end, digest(file))
    print(
        [
            (
                w.delay,
                w.scale,
                len(w.actions),
                len(w.positions),
                round(w.curve[-1]["net"], 6),
                len(w.misses),
                len(w.issues),
            )
            for w in wallets
        ]
    )


if __name__ == "__main__":
    report(int(sys.argv[1]), True)
