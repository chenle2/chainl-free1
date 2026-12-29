from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import isclose

from .feedback import from_wallet, require, signal_effect, stable_sum

HOUR = 3600
RULES = ("原方案", "盈利后暂停", "亏损后暂停", "六小时盈利后暂停", "全部暂停新开仓")


@dataclass(frozen=True)
class Entry:
    start: int
    asset: str
    recent: float | None
    longer: float | None
    timely: bool

    def omit(self, rule):
        require(rule in RULES, "未知的开仓规则")
        if not self.timely or rule == RULES[0]:
            return False
        if rule == RULES[4]:
            return True
        value = self.longer if rule == RULES[3] else self.recent
        return value is not None and (value < 0 if rule == RULES[2] else value > 0)


@dataclass(frozen=True)
class Slice:
    start: int
    asset: str
    position: float
    executions: int
    fees: float
    funding: float
    net: float
    entry: Entry | None


def review(wallet, start, stop, received):
    require(start < stop <= received and not (start % HOUR or stop % HOUR), "复核区间无效")
    series, records, pending = from_wallet(wallet, stop, received)
    require(not any(t["ts"] < stop * 1000 for t in pending), "区间内有成交缺少对应时段")
    require(sorted(series) == list(range(wallet["first"], stop, HOUR)), "未覆盖完整持仓路径")
    require(all(series[t].valid for t in range(start, stop, HOUR)), "评价区间存在无效账本")
    hours = {v["start"]: v for v in wallet["hours"] if v["end"] <= stop}
    history = {
        t: replace(bar, observed=max(bar.end, hours[t].get("observed", bar.end + HOUR)))
        for t, bar in series.items()
    }
    positions = defaultdict(float)
    active = {}
    slices = []
    flows = defaultdict(list)
    totals = defaultdict(list)
    for t, symbol, qty, count, fee, funding, net, _, timely in records:
        before = positions[symbol]
        positions[symbol] = qty
        if t < start:
            continue
        require(net is not None, "币种收益缺失")
        if count and abs(before) < 1e-9:
            effects = [signal_effect(history, t - HOUR, n, HOUR, t) for n in (1, 6)]
            short, long = (None if e is None else e["gain"] for e in effects)
            active[symbol] = Entry(t, symbol, short, long, bool(timely))
        entry = active.get(symbol)
        slices.append(Slice(t, symbol, qty, count, fee, funding, net, entry))
        totals[t].append(net)
        if entry is None:
            continue
        flows[symbol].append(net - hours[t]["realized"][symbol])
        if abs(qty) < 1e-9:
            require(abs(stable_sum(flows.pop(symbol))) < 1e-6, "从开仓至平仓的净额与已实现损益不一致")
            del active[symbol]
    baseline = {t: series[t].net for t in range(start, stop, HOUR)}
    for t, net in baseline.items():
        require(isclose(stable_sum(totals[t]), net, abs_tol=1e-7), "按币种核对小时净收益失败")
    return baseline, slices


def compare(baseline, slices, rule):
    omitted = [s for s in slices if s.entry is not None and s.entry.omit(rule)]
    excluded = defaultdict(list)
    retained = defaultdict(list)
    for s in slices:
        target = excluded if s.entry is not None and s.entry.omit(rule) else retained
        target[s.start].append(s.net)
    adjusted = {t: stable_sum(retained[t]) for t in baseline}
    for t in baseline:
        require(isclose(adjusted[t] + stable_sum(excluded[t]), baseline[t], abs_tol=1e-7), "配对差异核验失败")
    return adjusted, omitted


def performance(hourly, capital):
    balance = peak = capital
    drawdown = 0.0
    for net in hourly:
        balance += net
        peak = max(peak, balance)
        drawdown = max(drawdown, 1.0 - balance / peak)
    total = stable_sum(hourly)
    return {"net": total, "rate": total / len(hourly), "worst": min(hourly), "drawdownPct": 100 * drawdown}
