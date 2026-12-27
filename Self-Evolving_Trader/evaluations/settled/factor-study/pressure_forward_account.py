from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, asdict
from tempfile import TemporaryDirectory
import sys
import csv
import time
import math
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.exit_capacity import exit_rule, exit_targets
from sim.volume_allocation import match_volume
from pressure_engine import assigned, charge, allowance
from pressure_forward_market import ROOT, FIRST, END, PRIMARY, CONFIG, SIGNAL, NAMES, history, KEY
from pressure_forward_rotation import witness, matched, checks, entries, material, capacities, POLICY, risk_at
from portfolio_rotation import RiskSignal, limit_short


@dataclass
class Sleeve:
    cash: float
    held: np.ndarray
    reserve: np.ndarray
    restricted: np.ndarray


def initial():
    return Sleeve(10000.0, np.zeros(20), np.zeros(20), np.zeros(20, dtype=bool))


def funding(t):
    f = PRIMARY / "events" / str(t) / "funding.json"
    current = read(f)
    assert current["boundary"] == t
    values = {}
    for name, tick, cost, mark in current["rows"]:
        assert name in NAMES and t * 1000 <= tick < (t + 60) * 1000 and name not in values and mark > 0.0
        values[name] = cost * mark
    due = read(f.with_name("decision.json"))["due"]
    assert sorted(values) == sorted(due)
    payment = np.array([values.get(name, 0.0) for name in NAMES], dtype=float)
    assert np.isfinite(payment).all()
    return payment, digest(f)


def market(t, inputs, bars, prior, carry):
    assert bars.shape == (60, 20, 8) and prior.shape == (20,)
    high = bars[:, :, 1]
    low = bars[:, :, 2]
    assert np.all(high >= low)
    contract = bars[0, :, 0], bars[-1, :, 3], carry, inputs["volume"], inputs["tick"], np.ones(20), prior
    quote = np.column_stack(contract)
    assert np.isfinite(quote).all() and np.all(quote[:, [0, 1, 3, 4, 6]] > 0.0)
    return quote


def intents(t, book, plan, frame, inputs, cap, risk):
    gross = float(sum(abs(book.held * frame[:, 6])))
    cash = book.cash
    limit = 0.98 * (cash if plan["reinvest"] else min(cash, 10000.0))
    assert cash > 0.0
    step, minimum, notional = inputs["lot"]
    action = plan["due"]
    base = np.empty(20)
    w = np.array(plan["weights"])
    assigned(
        frame,
        book.held,
        limit,
        w,
        step,
        minimum,
        notional,
        plan["threshold"],
        base,
        action or gross > cash,
        action,
        gross,
    )
    limit_plan = exit_targets(
        t, CONFIG["月末"], book.held, base, book.restricted, step, minimum, cap, exit_rule(plan["lag"], 0.01)
    )
    flag = RiskSignal(np.array(risk["flag"]), np.array(risk["drop"]), np.array(risk["gap"]))
    limited = limit_short(
        book.held, limit_plan.target, frame[:, 0], step, minimum, limit, flag, POLICY[plan["safety"]]
    )
    assert np.all(abs(limited) <= abs(limit_plan.target) + step * 1.0e-8)
    return base, limit_plan, limited, limit


def settle_hour(t, book, plan, frame, inputs, cap, risk, bars):
    base, endplan, want, limit = intents(t, book, plan, frame, inputs, cap, risk)
    tick, minimum, notional = inputs["lot"]
    old = book.held
    shift = plan["lag"] // 60
    window = bars[shift : shift + 15]
    filled, avg, _, grid, _ = match_volume(
        old,
        want,
        tick,
        minimum,
        notional,
        limit,
        0.25,
        0.01,
        window[:, :, 0].T,
        window[:, :, 4:6].transpose(1, 0, 2),
        window[:, :, 6:8].transpose(1, 0, 2),
    )
    np.testing.assert_allclose(filled, old + tick * grid.sum(1), atol=1.0e-6, rtol=1.0e-12)
    small = abs(filled - old) < tick * 1.0e-7
    filled[small] = old[small]
    delta = filled - old
    op, cl, rate, vol, level, _, last = frame.T
    fees = np.zeros(20)
    execution = np.zeros(20)
    commission = np.zeros(20)
    slippage = np.zeros(20)
    expected = np.zeros(20)
    count = np.zeros(20, dtype=np.int64)
    minimum_time = np.zeros(20, dtype=np.int64)
    latest_time = np.zeros(20, dtype=np.int64)
    for j in range(20):
        expected[j] = allowance(abs(filled[j]) * cl[j], cl[j], vol[j], level[j], 2.0, 7.5, 4.0)
        trades = np.flatnonzero(grid[j])
        if small[j]:
            assert not len(trades)
            continue
        assert len(trades) > 0 and avg[j] > 0 and np.sign(delta[j]) == np.sign(grid[j, trades[0]])
        count[j] = len(trades)
        minimum_time[j] = int(t + plan["lag"] + 60 * trades[0])
        latest_time[j] = int(t + plan["lag"] + 60 * (trades[-1] + 1))
        side = int(delta[j] > 0.0)
        size = window[trades, j, 4 + side]
        prices = window[trades, j, 6 + side] / size
        amounts = tick[j] * grid[j, trades]
        assert np.all(abs(amounts) <= size * 0.01 + tick[j] * 1.0e-7)
        executed = float((amounts * prices).sum())
        slip = 0.0002 * (1.0 + np.sqrt(abs(delta[j]) * op[j] / max(1.0, 0.001 * vol[j])))
        slippage[j] = abs(executed) * slip
        commission[j] = abs(executed + slippage[j]) * 0.00075
        execution[j] = executed - delta[j] * op[j]
        fees[j] = charge(delta[j], op[j], avg[j], vol[j], 2.0, 7.5)
    np.testing.assert_allclose(fees, execution + slippage + commission, atol=1.0e-6, rtol=0.0)
    motion = old * (op - last) + filled * (cl - op)
    paid = old * rate
    adjustment = book.reserve - expected
    profit = motion - fees - paid + adjustment
    receipt = book.cash + profit.sum()
    assert receipt > 0.0 and math.isfinite(receipt)
    current = Sleeve(float(receipt), filled, expected, endplan.restricted)
    correction = np.abs(want - endplan.target) > tick * 1.0e-7
    traded = ~small
    unfilled = abs(want - filled) > tick * 1.0e-7
    return current, np.column_stack(
        (
            old,
            base,
            endplan.target,
            want,
            filled,
            delta,
            avg,
            op,
            cl,
            motion,
            -execution,
            -slippage,
            -commission,
            -paid,
            adjustment,
            profit,
            expected,
            abs(filled) * cl,
            correction,
            traded,
            unfilled,
            count,
            minimum_time,
            latest_time,
        )
    )


def verify_signal(t):
    seal = witness(t)
    source = ROOT / "plans" / f"{t}.json"
    plan = read(source)
    assert plan["archives"] == matched(t)
    assert plan["previous"] == [witness(v) for v in range(FIRST, t, 3600)]
    assert plan["study"] == KEY and plan["trial"] == digest(ROOT / "trial.json")
    assert plan["tapes"] == [digest(ROOT / "tape" / str(v) / "receipt.json") for v in range(SIGNAL, t, 3600)]
    assert all(
        read(ROOT / "tape" / str(v) / "receipt.json")["issued"] <= plan["issued"]
        for v in range(SIGNAL, t, 3600)
    )
    data = [material(v) for v in range(FIRST, t + 1, 3600)]
    targets, _, mask = entries(t, data)
    assert mask == plan["signals"]
    assert set(targets) == set(plan["targets"])
    for k, actual in plan["targets"].items():
        match = targets[k]
        expected = match.pop("weights")
        assert match == {key: value for key, value in actual.items() if key != "weights"}
        np.testing.assert_allclose(expected, actual["weights"], rtol=0.0, atol=1.0e-9)
    capacity = capacities(t, data[-1])
    for delay, v in plan["capacities"].items():
        np.testing.assert_allclose(v, capacity[delay], rtol=1.0e-13, atol=1.0e-8)
    assert risk_at(t, data[-1]["prices"]) == plan["safety"]
    return plan, data[-1], seal


def inspect(t, plan, frame, row, bars, books):
    details = []
    gains = []
    for key, intent in sorted(plan["targets"].items()):
        if key not in books:
            books[key] = initial()
        wallet = books[key]
        rule = intent["safety"]
        qty = np.array(plan["capacities"][str(intent["lag"])])
        risk = plan["safety"][str(rule)]
        updated, records = settle_hour(t, wallet, intent, frame, row, qty, risk, bars)
        books[key] = updated
        header = [
            t,
            key,
            intent["strategy"],
            rule,
            intent["phase"],
            intent["lag"],
            intent["reinvest"],
            int(intent["due"]),
        ]
        for code, values in zip(NAMES, records, strict=True):
            details.append([*header, code, *values])
        totals = records.sum(axis=0)
        net = updated.cash - wallet.cash
        assert abs(net - sum(totals[9:15])) < 1.0e-6 and abs(net - totals[15]) < 1.0e-6
        gross = float(totals[17])
        gains.append(
            [
                *header,
                wallet.cash,
                updated.cash,
                net,
                updated.cash - 10000.0,
                *totals[9:15],
                gross,
                float(totals[16]),
                int(totals[18]),
                int(totals[19]),
                int(totals[20]),
                int(totals[21]),
                int(updated.restricted.sum()),
            ]
        )
    assert len(details) == 2080 and len(gains) == 104
    return details, gains


def summary(books, elapsed, hours):
    rows = []
    paired = []
    for model, risk, step, _, title in CONFIG["规则"]:
        for reinvest in CONFIG["复投"]:
            for delay in CONFIG["延迟"]:
                names = [f"{model}-{risk}-{p}-{delay}-{reinvest}" for p in range(step)]
                values = [books[k].cash - 10000.0 for k in names]
                paid = [x for x in hours if x[1] in names]
                net = float(np.mean(values))
                assert len(paid) == step * elapsed
                assert abs(sum(x[10] for x in paid) / step - net) < 1.0e-6
                terms = np.array([x[12:18] for x in paid], dtype=float).sum(axis=0) / step
                assert abs(terms.sum() - net) < 1.0e-6
                rows.append(
                    [
                        model,
                        risk,
                        title,
                        reinvest,
                        delay,
                        step,
                        elapsed,
                        net,
                        net / elapsed,
                        min(values),
                        max(values),
                        *terms,
                        sum(x[20] for x in paid),
                        sum(x[21] for x in paid),
                        sum(x[22] for x in paid),
                        sum(x[23] for x in paid),
                    ]
                )
                if risk:
                    for p, name in enumerate(names):
                        licensed = books[name]
                        other = books[f"{model}-0-{p}-{delay}-{reinvest}"]
                        affected = sum(x[20] for x in paid if x[1] == name)
                        if not affected:
                            assert abs(licensed.cash - other.cash) < 1.0e-6 and np.array_equal(
                                licensed.held, other.held
                            )
                        paired.append(
                            [
                                model,
                                risk,
                                reinvest,
                                delay,
                                p,
                                elapsed,
                                affected,
                                licensed.cash - 10000.0,
                                other.cash - 10000.0,
                                licensed.cash - other.cash,
                                int(np.count_nonzero(licensed.held != other.held)),
                            ]
                        )
    return rows, paired


COMMON = "整点 账户 模型 防护 相位 延迟 复投 计划调仓 "
HEADERS = {
    "assets": COMMON
    + "合约 期初持仓 初步目标 容量目标 最终目标 期末持仓 成交量 成交均价 开盘 收盘 行情 执行时点 滑点 手续费 资金费 退出准备变动 净收益 期末准备 名义金额 防护改变 有成交 未成交 分笔 成交最早开始 成交最晚结束",
    "hours": COMMON
    + "期初 期末 净收益 累计净收益 行情 执行时点 滑点 手续费 资金费 退出准备变动 绝对持仓 期末准备 防护改变 成交合约 未完成 分笔 容量限制",
    "accounts": "模型 防护 说明 复投 延迟 独立偏移 小时 平均净收益 每小时 最低 最高 行情 执行时点 滑点 手续费 资金费 退出准备变动 防护改变 成交合约 未完成 分笔",
    "pairs": "模型 防护 复投 延迟 相位 小时 防护改变 试验 对照 净增量 期末不同",
}


def paths(now):
    assert FIRST < now <= END and now % 3600 == 0
    ledger = {}
    trades = []
    hours = []
    links = []
    for t in range(FIRST, now, 3600):
        plan, row, seal = verify_signal(t)
        bars = history(t + 3600)
        prior = history(t)[-1, :, 3]
        paid, proof = funding(t)
        frame = market(t, row, bars, prior, paid)
        detail, results = inspect(t, plan, frame, row, bars, ledger)
        trades.extend(detail)
        hours.extend(results)
        links.append([t, seal, proof, digest(ROOT / "tape" / str(t + 3600) / "receipt.json")])
    outcome, paired = summary(ledger, (now - FIRST) // 3600, hours)
    return dict(assets=trades, hours=hours, accounts=outcome, pairs=paired), links


def export_tables(root, table):
    hashes = {}
    for k, rows in table.items():
        names = HEADERS[k].split()
        assert rows and all(len(v) == len(names) for v in rows), k
        f = root / (k + ".csv")
        write_csv(f, names, rows)
        hashes[f.name] = digest(f)
    return hashes


def validate(path, rows):
    with path.open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    assert table[0] == HEADERS[path.stem].split()
    for supplied, actual in zip(table[1:], rows, strict=True):
        for val, x in zip(supplied, actual, strict=True):
            if isinstance(x, str):
                assert val == x
            else:
                assert abs(float(val) - float(x)) <= max(1.0e-8, abs(float(x)) * 1.0e-11)


def settle(t, write):
    trial = checks()
    assert t <= time.time() and FIRST < t <= END
    result, links = paths(t)
    folder = ROOT / "outcomes" / str(t)
    destination = folder / "report.json"
    if write and not destination.exists():
        folder.mkdir(exist_ok=True, parents=True)
        hashes = export_tables(folder, result)
        frozen(
            destination,
            dict(
                through=t,
                source=digest(Path(__file__)),
                trial=trial,
                market=links,
                files=hashes,
                finished=t == END,
                lead=FIRST,
            ),
        )
    report = read(destination)
    assert (
        report["source"] == digest(Path(__file__))
        and report["through"] == t
        and report["trial"] == trial
        and report["market"] == links
    )
    for k, values in result.items():
        path = folder / (k + ".csv")
        assert digest(path) == report["files"][path.name]
        validate(path, values)
    print("新模拟", utc(t), len(result["assets"]), len(result["hours"]), digest(destination))
    print(
        "方案、防护、延迟、净收益、变更",
        [(r[0], r[1], r[4], round(r[7], 4), r[17]) for r in result["accounts"] if r[3] == 0 and r[4] == 180],
    )


def simulate_past(state):
    from pressure_forward_rotation import features

    price = history(SIGNAL)
    ledger = {}
    hours = []
    pieces = []
    sample = []
    names = [SIGNAL - 7200, SIGNAL - 3600]
    for i, t in enumerate(names):
        row, _, _ = features(state, t)
        sample.append(row)
        plans, risk, _ = entries(FIRST + i * 3600, sample)
        cap = {str(d): np.full((20, 2), 1.0e7).tolist() for d in CONFIG["延迟"]}
        plan = dict(targets=plans, safety=risk, capacities=cap)
        onset = len(price) - 60 * (2 - i)
        bars = price[onset : onset + 60]
        frame = market(t, row, bars, price[onset - 1, :, 3], funding(t)[0])
        rows, detail = inspect(t, plan, frame, row, bars, ledger)
        assert len(plans) == 104 and len(ledger) == 104
        hours.extend(detail)
        pieces.extend(rows)
    simple, paired = summary(ledger, 2, hours)
    tables = dict(assets=pieces, hours=hours, accounts=simple, pairs=paired)
    with TemporaryDirectory() as tmp:
        export_tables(Path(tmp), tables)
        for k, rows in tables.items():
            validate(Path(tmp) / (k + ".csv"), rows)
    print("仅用于既有行情上的一致性验证", len(ledger), len(pieces), sum(v[21] for v in hours))


def register():
    from pressure_forward_rotation import RULES, modules
    from experiment_rules import verify

    paths = [
        "pressure_forward_market.py",
        "pressure_forward_rotation.py",
        "portfolio_rotation.py",
        "pressure_forward_account.py",
        "pressure_engine.py",
    ]
    snapshot = verify(RULES.parent)
    raw = read(ROOT / "tape" / str(SIGNAL) / "receipt.json")
    assert raw["end"] == FIRST - 3600 and history(SIGNAL).shape == (10080, 20, 8)
    src = Path(__file__).parent
    programs = {k: digest(src / k) for k in paths}
    reference = ROOT / "trial.json"
    if not reference.exists():
        when = time.time_ns() // 1000000
        assert when < FIRST * 1000
        frozen(
            reference,
            dict(
                locked=KEY,
                snapshot=digest(RULES),
                revision=snapshot["revision"],
                registered=when,
                programs=programs,
                modules=modules(),
                begin=FIRST,
                end=END,
                safety={str(k): asdict(v) for k, v in POLICY.items()},
                symbols=list(NAMES),
                history=digest(ROOT / "tape" / str(SIGNAL) / "receipt.json"),
                paper=True,
            ),
        )
    print("预登记", checks(), utc(FIRST), utc(END))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        simulate_past(Path(sys.argv[2]))
    elif cmd == "register":
        register()
    elif cmd == "after":
        settle(int(sys.argv[2]), True)
    elif cmd == "verify":
        settle(int(sys.argv[2]), False)
    else:
        raise ValueError()
