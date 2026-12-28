from __future__ import annotations
from dataclasses import dataclass
import math
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def stable_sum(values):
    answer = math.fsum(values)
    require(math.isfinite(answer), "收益资料包含非有限值")
    return answer


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    net: float
    fees: float
    funding: float
    count: int
    exposure: float
    valid: bool
    cause: str
    observed: int

    def outcome(self):
        if not self.valid:
            return "待核对"
        if self.net < 0:
            return "亏损"
        if self.net > 0:
            return "盈利"
        return "持平"


def classify(gain, cost, financing, market, timing, complete):
    if not complete:
        return "资料未齐"
    if abs(gain) < 1.0e-10:
        return "等待或持平"
    if gain > 0:
        return "扣费后盈利"
    if gain + cost >= 0 and cost > 0:
        return "计入手续费后转亏"
    if gain + financing >= 0 and financing > 0:
        return "计入资金费后转亏"
    if gain + cost + financing >= 0:
        return "费用合计后转亏"
    if market is None:
        return "价格与执行尚待分解"
    if market >= 0:
        return "调仓与执行抵消正向行情"
    if timing is not None and timing < market:
        return "调仓时点影响较大"
    return "持有期间行情不利"


def signal_effect(series, through, lookback, interval, at):
    require(lookback > 0 and interval > 0 and through <= at, "反馈时点不合法")
    required = [series.get(through - k * interval) for k in range(lookback, 0, -1)]
    available = [
        v
        for v in required
        if v and v.valid and v.end <= through and v.observed <= at and v.end - v.start == interval
    ]
    if len(available) != lookback:
        return None
    gross = stable_sum(v.net for v in available)
    fees = stable_sum(v.fees for v in available)
    funding = stable_sum(v.funding for v in available)
    return dict(
        through=available[-1].end,
        fromTime=available[0].start,
        periods=len(available),
        gain=gross,
        fees=fees,
        funding=funding,
        actions=sum(v.count for v in available),
        latest=max(v.observed for v in available),
        positive=sum(v.net > 0 for v in available),
        negative=sum(v.net < 0 for v in available),
        factor=classify(gross, fees, funding, None, None, True),
    )


def collapse(observations):
    seen = {}
    for key, value in observations:
        if key in seen:
            require(abs(value - seen[key]) < 1.0e-7, "同一事件存在不一致的收益")
        else:
            seen[key] = value
    return seen


def agreement(forecasts, choices, minimum):
    require(minimum > 0, "最少对照组数无效")
    same = []
    opposing = []
    ignored = []
    for cohort, votes in forecasts.items():
        directions = {}
        for ledger, sign, history in votes:
            if not sign or history is None or not history["periods"]:
                ignored.append(ledger)
                continue
            directions.setdefault(sign, []).append((ledger, history))
        for sign, rows in directions.items():
            scores = collapse(
                (
                    (round(item["gain"], 8), round(item["fees"], 8), item["periods"], item["positive"]),
                    item["gain"],
                )
                for _, item in rows
            )
            score = median(scores.values())
            if sign == choices:
                same.append((cohort, score, len(scores)))
            else:
                opposing.append((cohort, score, len(scores)))
    supporting = sum(v > 0 for _, v, _ in same)
    opposing_positive = sum(v > 0 for _, v, _ in opposing)
    pairs = {c for c, _, _ in same} | {c for c, _, _ in opposing}
    use_reduced = len(pairs) >= minimum and len(same) > 0 and supporting == 0 and opposing_positive > 0
    return dict(called=len(pairs), same=same, opposed=opposing, ignored=ignored, reduced=use_reduced)


def from_wallet(wallet, clock, received):
    first = int(wallet["first"])
    trades = {}
    pending = []
    for event in wallet["trades"]:
        stamp = int(event["ts"]) // 1000
        require(
            first <= stamp and float(event["price"]) > 0 and math.isfinite(float(event["quantity"])),
            "成交时间或金额无效",
        )
        if stamp >= clock:
            pending.append(event)
        else:
            trades.setdefault(stamp // 3600 * 3600, []).append(event)
    charges = {int(e["time"]): e["amounts"] for e in wallet["charges"]}
    forecasts = {int(e["boundary"]): e for e in wallet["forecasts"]}
    series = {}
    instrument = []
    counts = {}
    for row in wallet["hours"]:
        t = int(row["start"])
        stop = int(row["end"])
        require(stop == t + 3600 and t not in series and t >= first, "小时记录重复或存在截断")
        if stop > clock:
            pending.extend(trades.pop(t, []))
            continue
        executions = trades.pop(t, [])
        entries = {}
        for e in executions:
            n = e["symbol"]
            entries.setdefault(n, []).append(e)
            counts[n] = counts.get(n, 0.0) + float(e["quantity"])
        complete = bool(row["pnl"]) and not row["invalid"] and all(v is not None for v in row["pnl"].values())
        gain = stable_sum(map(float, row["pnl"].values())) if complete else 0.0
        fees = stable_sum(float(e["fee"]) for e in executions)
        amount = stable_sum(abs(float(e["quantity"]) * float(e["price"])) for e in executions)
        financing = stable_sum(map(float, charges.get(t, {}).values()))
        cue = forecasts.get(t)
        timely = cue is not None and int(cue["input_end"]) <= int(cue["issued"]) <= t
        reason = classify(gain, fees, financing, None, None, complete)
        series[t] = Window(
            t, stop, gain, fees, financing, len(executions), amount, complete, reason, received
        )
        universe = set(row["pnl"]) | set(entries) | set(charges.get(t, {})) | set(counts)
        for name in sorted(universe):
            fills = entries.get(name, [])
            fee = stable_sum(float(e["fee"]) for e in fills)
            funding = float(charges.get(t, {}).get(name, 0.0))
            position = counts.get(name, 0.0)
            net = float(row["pnl"][name]) if complete and name in row["pnl"] else None
            if not fills and not funding and abs(position) < 1.0e-7 and not net:
                continue
            sign = 0
            if timely:
                allocation = cue.get("allocation") or {}
                targets = allocation.get("weights") or cue.get("side") or {}
                weight = float(targets.get(name, 0.0) or 0.0) if isinstance(targets, dict) else 0.0
                sign = int(weight > 0) - int(weight < 0)
            instrument.append([t, name, position, len(fills), fee, funding, net, sign, int(timely)])
    for rows in trades.values():
        pending.extend(rows)
    require(
        sum(v.count for v in series.values()) + len(pending) == len(wallet["trades"]),
        "成交明细与已归档小时不一致",
    )
    return series, instrument, pending
