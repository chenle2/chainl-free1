from __future__ import annotations
from copy import deepcopy
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from sim.attribution import account, midpoint
from sim.group_ledger import read, frozen, advance
from sim.paper import new_account
from sim.regime_observation import digest
from decision_clock import write_table, bjt
from decision_archive import table
from joint_plan import verify_composite, FOLDER
from sizing_forward import OPEN, END, BOOK, collect, OUT

KEY = "db14bcd8f9ba198c4cc290f18cdf2f20fa406b6410021ca4e8ef7fd775d609c1"
SPEC = OUT / "allocation-components-follow.json"
D = read(SPEC)["design"]
META = OUT / "allocation-components.json"
LABELS = read(META)["design"]["versions"]
HOME = FOLDER / "budget-matching"
AT = D["point"]
STAMP = HOME / "weights.json"


def cap(plan, amount, volume):
    return {
        s: math.copysign(min(abs(x) * 9800, 0.25 * 0.98 * amount, 0.0025 * volume[s]), x)
        for s, x in plan.items()
    }


def both(values):
    return math.fsum(max(v, 0.0) for v in values.values()), -math.fsum(min(v, 0.0) for v in values.values())


def common(size, left, right):
    buy, sell = both(size)
    return {
        s: x * (left / max(buy, 1e-7) if x > 0 else right / max(sell, 1e-7)) / 9800 for s, x in size.items()
    }


def calculate():
    receipt = read(SPEC)
    assert digest(SPEC) == KEY and all(digest(Path(k)) == v for k, v in receipt["sources"].items())
    assert D["anchor"] == OPEN and D["end"] == END and AT == OPEN + 4 * 3600
    joint = verify_composite()["pairs"]
    previous = joint["0"]["allocation"]
    new = {s: 0.375 * joint["2"]["allocation"][s] + 0.625 * joint["3"]["allocation"][s] for s in previous}
    raw = BOOK / f"events/{OPEN}/decision.json"
    quote = read(raw)["targets"]["ridge-short"]["volume"]
    old, newer = [cap(group, 7500.0, quote) for group in (previous, new)]
    left, right = [min(x, y) for x, y in zip(both(old), both(newer), strict=True)]
    sizes = [previous, new, common(old, left, right), common(newer, left, right)]
    for raw_weights in (previous, new):
        sizes.append({s: v * 8.0 / 9.0 for s, v in raw_weights.items()})
    for k in [2, 3]:
        amounts = both(cap(sizes[k], 7500.0, quote))
        assert abs(amounts[0] - left) < 1.0e-6 and abs(amounts[1] - right) < 1.0e-6
    assert all(math.fsum(abs(v) for v in weights.values()) <= 0.750001 for weights in sizes)
    return dict(plan=KEY, version=digest(Path(__file__)), weights=sizes, buy=left, sell=right)


def restore():
    expected = calculate()
    plan = read(STAMP)
    assert plan == dict(**expected, stamp=plan["stamp"])
    assert read(SPEC)["issued_ms"] <= plan["stamp"] < (AT + 3600) * 1000
    return plan


def roll(index, weights, mode, tape, stop):
    model = deepcopy(read(BOOK / "ridge-short/model.json"))
    parameters = model["scenario"]["costs"]
    if mode == "pressure":
        parameters["commission"] *= 1.5
        parameters["slippage"] *= 2.0
    state = new_account(model, KEY, OPEN)
    track = []
    amounts = []
    last = {}
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for tick in range(OPEN, stop + 1, 3600):
            market, order, pay, terminal = tape[tick]
            request = None
            if not terminal:
                reference = order["targets"]["ridge-short"]
                assert reference["due"] == (tick == OPEN)
                allocation = dict(reference, reinvest=False, weights=weights)
                request = dict(order, targets={str(index): allocation})
            advance(state, work, str(index), request, market, pay, terminal)
            value = math.fsum(state["mark"]["nav"].values())
            track.append([mode, index, bjt(tick), value])
            last[tick] = value
            if tick == OPEN:
                for s, pos in state["positions"].items():
                    mid = midpoint(market["entries"][s]["book"])
                    amounts.append([mode, index, s, pos["qty"], mid, pos["qty"] * mid, weights[s]])
        assert not state["invalid"] and not any(v["invalid"] for v in state["hours"])
        _, parts = account(work, state, OPEN, stop, tape[OPEN][0]["before"], tape[stop][0]["before"])
        assert not parts.missing and abs(value - parts.net) < 1.0e-6
        assert all(z["ts"] < (OPEN + 3600) * 1000 for z in state["trades"])
    first, second = both({r[2]: r[5] for r in amounts})
    draw = peak = 0.0
    for row in track:
        peak = max(peak, row[3])
        draw = max(draw, 100.0 * (peak - row[3]) / (10000.0 + peak))
    h = (stop - OPEN) // 3600
    summary = [
        mode,
        index,
        LABELS[index],
        h,
        parts.net,
        parts.net / h,
        draw,
        first,
        second,
        first + second,
        first - second,
        parts.price_pnl + parts.spread,
        -parts.spread,
        -parts.fee,
        -parts.funding,
        -parts.reserve,
        parts.count,
        last[AT],
        value - last[AT],
    ]
    return summary, amounts, track


def compare(stop):
    plan = restore()
    assert AT <= stop <= END
    _, tape, records = collect(stop)
    rows = []
    holdings = []
    curves = []
    comparisons = []
    reference = FOLDER / f"{stop}/review.json"
    known = read(reference)
    assert known["tables"]["values.csv"] == digest(reference.parent / "values.csv")
    original = table(reference.parent / "values.csv")[0]
    for mode in ("regular", "pressure"):
        group = []
        for idx, weights in enumerate(plan["weights"]):
            case, assets, track = roll(idx, weights, mode, tape, stop)
            group.append(case)
            rows.append(case)
            holdings += assets
            curves += track
            if mode == "regular" and idx == 0:
                for col, label in (
                    (4, "净收益"),
                    (6, "最大回撤"),
                    (9, "首笔后总持仓"),
                    (10, "首笔后净持仓"),
                    (16, "成交数"),
                ):
                    assert abs(case[col] - float(original[label])) < 1.0e-6
        for i, j in [(1, 0), (3, 2), (1, 3), (2, 0), (5, 0), (5, 4)]:
            a, b = group[i], group[j]
            effect = a[4] - b[4]
            contributions = [a[k] - b[k] for k in range(11, 16)]
            assert abs(effect - math.fsum(contributions)) < 1.0e-6
            comparisons.append(
                [
                    mode,
                    i,
                    j,
                    effect,
                    effect / a[3],
                    a[6] - b[6],
                    a[7] - b[7],
                    a[8] - b[8],
                    a[10] - b[10],
                    a[17] - b[17],
                    a[18] - b[18],
                    *contributions,
                ]
            )
    dest = HOME / str(stop)
    dest.mkdir(parents=True, exist_ok=True)
    evidence = dict(
        [
            write_table(dest, key, titles, content)
            for key, titles, content in (
                (
                    "scores",
                    "费用 编号 方法 小时 净收益 每小时 回撤 实际多头 实际空头 总敞口 净敞口 价格影响 价差滑点 手续费 资金费 估值准备 成交数 截至20时累计 20时后增量",
                    rows,
                ),
                (
                    "comparison",
                    "费用 候选 基准 全部增量 每小时增量 回撤变化 多头差 空头差 净敞口差 20时前 20时后 价格影响 执行成本差 手续费差 资金费差 估值变化差",
                    comparisons,
                ),
                ("orders", "费用 编号 合约 实际数量 成交时中间价 实际带符号名义额 初始目标权重", holdings),
                ("hours", "费用 编号 北京时间 总净收益", curves),
            )
        ]
    )
    if stop > AT:
        assert evidence["orders.csv"] == digest(HOME / str(AT) / "orders.csv")
    frozen(
        dest / "replay.json",
        dict(
            hypothesis=KEY,
            policy=digest(STAMP),
            program=digest(Path(__file__)),
            data=records,
            control=digest(reference),
            files=evidence,
            through=stop,
            reason=D["armed"],
        ),
    )
    print(
        len(rows),
        len(holdings),
        [
            (r[0], r[1], r[2], round(r[3], 5), round(r[10], 5))
            for r in comparisons
            if (r[1], r[2]) in ((1, 0), (3, 2))
        ],
    )


def main(stage, stop):
    if stage == "freeze":
        if not STAMP.exists():
            data = calculate()
            now = time.time_ns() // 1000000
            assert read(SPEC)["issued_ms"] <= now < (AT + 3600) * 1000
            frozen(STAMP, dict(**data, stamp=now))
        print(restore()["stamp"], digest(STAMP))
        return
    assert stage == "evaluate"
    compare(stop)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
