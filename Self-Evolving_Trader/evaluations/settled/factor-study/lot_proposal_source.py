from __future__ import annotations
from pathlib import Path
from decimal import Decimal, ROUND_FLOOR
from copy import deepcopy
from itertools import product
import sys
import time
import math
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from family_report import ROOT
from gain_proposal import PRIOR, TARGET, OPEN, BOOK, DIR, verify
from gain_trial import measurements, trial
from decision_archive import table
from decision_clock import write_table

SOURCE = ROOT / "discrete-reduction.json"
KEY = "6120c217837aee88114c10edf949d420d6534a32f0550b8849fdd1ceff407352"
HOME = DIR / "step-matching"
FILE = HOME / "alternative.json"


def dec(x):
    return Decimal(str(x))


def choose(ref, prices, rules):
    quantities = {s: dec(q) for s, q in ref["initial"].items() if q > 0}
    names = sorted(quantities)
    p = {s: dec(prices[s]) for s in names}
    long = ref["plans"][1]
    assert len(long) == 1
    target = sum((quantities[s] - dec(value)) * p[s] for s, value in long.items())
    total = sum(p[s] * q for s, q in quantities.items())
    sizes = {s: quantities[s] * target / total for s in names}
    allowed = []
    for s in names:
        limit = dec(rules[s]["step"])
        minimum = dec(rules[s]["minimum"])
        lower = (sizes[s] / limit).to_integral_value(rounding=ROUND_FLOOR) * limit
        upper = lower + limit if sizes[s] != lower else lower
        grid = sorted(
            {
                v
                for v in [lower, upper]
                if (v == 0 or v >= minimum) and (v == quantities[s] or quantities[s] - v >= minimum)
            }
        )
        if not grid:
            raise ValueError(f"{s} 没有相邻的合法减仓量")
        allowed.append(grid)

    def ledger(v):
        return sum(q * p[s] for s, q in zip(names, v, strict=True))

    def loss(v):
        return (
            abs(target - ledger(v)),
            sum(abs(q - sizes[s]) * p[s] for s, q in zip(names, v, strict=True)),
            v,
        )

    points = math.prod(len(v) for v in allowed)
    assert 0 < points <= 2**20
    best = min(product(*allowed), key=loss)
    original = ref["plans"][2]
    original_sum = sum((quantities[s] - dec(original.get(s, quantities[s]))) * p[s] for s in names)
    updated = {s: float(quantities[s] - q) for s, q in zip(names, best, strict=True) if q > 0}
    assert not set(updated) & set(ref["plans"][5])
    return dict(
        distributed=updated | ref["plans"][5],
        combinations=points,
        wanted=float(target),
        before=float(original_sum),
        after=float(ledger(best)),
    )


def prepare():
    clause = read(SOURCE)
    assert digest(SOURCE) == KEY and all(digest(Path(k)) == v for k, v in clause["sources"].items())
    event = verify()
    raw = read(BOOK / f"events/{PRIOR}/market.json")
    rules = {s: r["rules"] for s, r in raw["entries"].items()}
    actions = {
        name: choose(profile, event["prices"], rules)
        for name, profile in event["books"].items()
        if profile["eligible"]
    }
    assert len(actions) == 8
    return dict(terms=KEY, program=digest(Path(__file__)), proposals=actions, estimate_at=PRIOR)


def validate():
    current = read(FILE)
    proposed = prepare()
    assert all(proposed[k] == v for k, v in current.items())
    assert read(SOURCE)["issued_ms"] <= current["evaluated"] < (TARGET + 3600) * 1000
    return current["proposals"]


def run(stop):
    assert stop in [TARGET + 3600 * h for h in read(SOURCE)["design"]["hours"]]
    plans = validate()
    original = measurements(stop)
    folder = DIR / str(stop)
    observed = read(folder / "verification.json")
    assert digest(folder / "contrast.csv") == observed["tables"]["contrast.csv"]
    checks = {r["账户"]: r for r in table(folder / "contrast.csv")}
    saved = table(folder / "accounts.csv")
    left = deepcopy(original[0])
    for key, alt in plans.items():
        left["books"][key]["plans"][4] = alt["distributed"]
    follow = (left, *original[1:])
    audit = []
    orders = []
    for key, note in plans.items():
        direct, d_orders, _ = trial(key, 3, stop, original, OPEN, TARGET)
        regular, r_orders, _ = trial(key, 4, stop, original, OPEN, TARGET)
        revised, n_orders, _ = trial(key, 4, stop, follow, OPEN, TARGET)
        for row, arm in [(direct, 3), (regular, 4)]:
            source = next(item for item in saved if item["账户"] == key and int(item["编号"]) == arm)
            assert abs(float(source["后续收益"]) - row[9]) < 1.0e-7
            assert abs(float(source["全程净收益"]) - row[16]) < 1.0e-7
            assert abs(float(source["成交额"]) - row[6]) < 1.0e-7

        def side(batch):
            return [r[2:] for r in batch if r[4] < 0]

        def longs(batch):
            return math.fsum(r[9] for r in batch if r[4] > 0)

        assert side(d_orders) == side(r_orders) == side(n_orders)
        selected = longs(d_orders)
        previous = longs(r_orders)
        now = longs(n_orders)
        old_pct = 100 * abs(selected - previous) / selected
        pct = 100 * abs(selected - now) / selected
        assert abs(old_pct - float(checks[key]["多头差距百分比"])) < 1.0e-6
        assert abs(direct[9] - regular[9] - float(checks[key]["双侧对分散增量"])) < 1.0e-6
        audit.append(
            [
                key,
                note["combinations"],
                note["wanted"],
                note["before"],
                note["after"],
                selected,
                previous,
                now,
                old_pct,
                pct,
                int(old_pct <= 1.0),
                int(pct <= 1.0),
                direct[9] - regular[9],
                direct[9] - revised[9],
                revised[9] - regular[9],
                revised[10] - regular[10],
                revised[16],
                math.fsum(r[10] for r in n_orders) - math.fsum(r[10] for r in r_orders),
            ]
        )
        orders.extend(n_orders)
    dest = HOME / str(stop)
    dest.mkdir(exist_ok=True, parents=True)
    files = dict(
        [
            write_table(
                dest,
                "checks",
                "账户 组合数 估计指定 估计原分散 估计修正分散 实际指定 实际原分散 实际修正分散 原偏差百分比 修正偏差百分比 原可比 修正可比 对原分散净增量 对修正分散净增量 修正对照变化 新旧分散回撤差 修正分散全程净收益 手续费差",
                audit,
            ),
            write_table(
                dest,
                "receipts",
                "账户 方案 合约 成交时刻 原持仓 调整后持仓 成交数量 中间价 成交价 交易额 手续费 价差滑点 盘口摘要",
                orders,
            ),
        ]
    )
    if stop > TARGET:
        assert files["receipts.csv"] == digest(HOME / str(TARGET) / "receipts.csv")
    frozen(
        dest / "status.json",
        dict(
            through=stop,
            proposal=digest(FILE),
            original=digest(folder / "verification.json"),
            code=digest(Path(__file__)),
            records=files,
            match_before=sum(r[10] for r in audit),
            match_after=sum(r[11] for r in audit),
        ),
    )
    print(stop, len(audit), sum(v[10] for v in audit), sum(v[11] for v in audit))
    print(next(r for r in audit if r[0] == "limits-4"))


def main(mode, at):
    if mode == "freeze" and not FILE.exists():
        data = prepare()
        now = time.time_ns() // 1000000
        assert read(SOURCE)["issued_ms"] <= now < (TARGET + 3600) * 1000
        frozen(FILE, dict(**data, evaluated=now))
    if mode == "read":
        run(at)
    elif mode == "freeze":
        print(digest(FILE), validate()["limits-4"])
    else:
        raise ValueError("未知操作")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
