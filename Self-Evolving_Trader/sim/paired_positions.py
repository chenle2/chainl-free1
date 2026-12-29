from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, pairwise

from .feedback import require, stable_sum


@dataclass(frozen=True)
class Position:
    arm: str
    start: int
    end: int
    qty: float
    gross: float
    fee: float
    funding: float
    net: float


def connected(legs):
    group = []
    stop = -1
    for leg in sorted(legs, key=lambda v: (v.start, v.end, v.arm)):
        if group and leg.start >= stop and leg.start != group[-1].start:
            yield group
            group = []
        group.append(leg)
        stop = max(stop, leg.end)
    if group:
        yield group


def classify(old, new):
    if not old:
        return "新增持仓"
    if not new:
        return "取消持仓"
    if len(old) != 1 or len(new) != 1:
        return "多次进出"
    a, b = old[0], new[0]
    if a.start != b.start:
        return "提前入场" if a.start > b.start else "延迟入场"
    if abs(a.qty - b.qty) > 1e-8:
        return "数量改变"
    if a.end != b.end:
        return "提前退出" if a.end > b.end else "延迟退出"
    return "结果相同" if abs(a.net - b.net) < 1e-8 else "成交差异"


def paired(records):
    inventory = defaultdict(list)
    expected = []
    for r in records:
        expected.append(float(r["增量"]))
        for arm in ("原", "新"):
            q = float(r[arm + "数量"])
            if not q:
                continue
            leg = Position(
                arm,
                int(r["开仓"]),
                int(r[arm + "离场"]),
                q,
                *(float(r[arm + s]) for s in ("毛收益", "手续费", "资金费", "净额")),
            )
            require(
                leg.start <= leg.end and abs(leg.net - (leg.gross - leg.fee - leg.funding)) < 1e-7,
                "持仓明细未核平",
            )
            inventory[r["币种"], int(q > 0) - int(q < 0)].append(leg)
    events = []
    for (name, side), legs in sorted(inventory.items()):
        for group in connected(legs):
            arms = {k: list(v) for k, v in groupby(sorted(group, key=lambda e: e.arm), key=lambda e: e.arm)}
            old, new = arms.get("原", []), arms.get("新", [])
            for chain in (old, new):
                require(all(a.end <= b.start for a, b in pairwise(chain)), "同一账户的持仓时间重叠")
            delta = [
                stable_sum(getattr(v, key) * (1 if v.arm == "新" else -1) for v in group)
                for key in ("gross", "fee", "funding", "net")
            ]
            events.append(
                [
                    name,
                    side,
                    group[0].start,
                    max(v.end for v in group),
                    classify(old, new),
                    len(old),
                    len(new),
                    stable_sum(v.net for v in old),
                    stable_sum(v.net for v in new),
                    *delta,
                ]
            )
    require(abs(stable_sum(v[-1] for v in events) - stable_sum(expected)) < 1e-6, "按持仓路径归因未核平")
    return events
