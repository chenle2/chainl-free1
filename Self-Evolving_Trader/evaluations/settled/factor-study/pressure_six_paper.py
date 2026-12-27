from __future__ import annotations
import sys
import time
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc
from sim import (
    paper,
    book_receipt,
    volume_allocation,
    rotation_strategy,
    interest_turnover,
    portfolio_rotation,
)
from sim.interest_turnover import tilt_shorts, TurnoverPolicy
from sim.portfolio_rotation import combine_targets
from pressure_forward_market import ROOT as OBSERVATION, PRIMARY, history, NAMES, CONFIG
from pressure_forward_rotation import material, checks
from pressure_forward_account import funding, verify_signal, market, settle_hour, initial, intents, Sleeve
from pressure_matching_engine import adjusted
from pressure_engine import allowance
from pressure_audit import HOME

PLAN = HOME / "forward-82.json"
KEY = "2cad3e8c366df62ba518edea193d4857a53fa6706f9c8f3dc424aff207a3cad6"
assert digest(PLAN) == KEY
SPEC = read(PLAN)["design"]
BEGIN = SPEC["开始"]
STOP = SPEC["截止"]
ROOT = Path("evaluations/live/six-rotation")
RULES = Path("evaluations/settled/principle-snapshots/six-rotation-82")
EXECUTIONS = (0, 180, 600)


def register(issue):
    from experiment_rules import verify

    assert all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert checks() == SPEC["前置"] and CONFIG["月末"] - STOP > 8 * 3600
    assert STOP - BEGIN == 6 * 3600 and SPEC["模型"][0][0] == 13
    for code, scale, threshold, paired, label in SPEC["模型"]:
        if code not in (52, 53):
            continue
        model = rotation_strategy.profile(code)
        assert (
            model.interval == 1 and model.tilt_before_netting and model.entry.turnover_threshold == threshold
        )
        assert model.turnover == TurnoverPolicy(24, 16, 0.25, 2.0, scale) and model.holding.stride == 6
    rules = verify(RULES)
    source = {
        module.__name__: digest(Path(module.__file__))
        for module in (
            paper,
            book_receipt,
            rotation_strategy,
            volume_allocation,
            interest_turnover,
            portfolio_rotation,
        )
    }
    spec = dict(
        plan=KEY,
        source=digest(Path(__file__)),
        modules=source,
        snapshot=digest(RULES / "principles.json"),
        revision=rules["revision"],
        symbols=list(NAMES),
        first=BEGIN,
        stop=STOP,
        paper=True,
    )
    filepath = ROOT / "trial.json"
    if issue and not filepath.exists():
        mark = time.time_ns() // 1000000
        assert mark < BEGIN * 1000
        frozen(filepath, dict(**spec, issued=mark))
    original = read(filepath)
    assert original.pop("issued") < BEGIN * 1000 and original == spec
    return digest(filepath)


def signal(rows, t):
    assert 1 <= len(rows) <= 6 and t % 3600 == 0
    weights = {}
    for code, scale, limit, paired, label in SPEC["模型"]:
        parts = []
        for i, row in enumerate(rows):
            when = t - (len(rows) - 1 - i) * 3600
            first = np.where(row["opposed"] | row["crowded"], 0.0, row["proposal"])
            clock = np.arange(when - 25 * 3600, when - 3600, 3600)
            policy = TurnoverPolicy(24, 16, 0.25, 2.0, scale)
            values = tilt_shorts(first, clock, row["volume168"][-24:], row["oi"][-1], when, policy)
            np.testing.assert_array_equal(values.targets[first >= 0.0], first[first >= 0.0])
            assert abs(values.targets.sum() - first.sum()) < 1.0e-8
            parallel = rotation_strategy.allocated_shorts(
                first[None, :], values.scores[None, :], values.active[None, :], policy
            )
            np.testing.assert_allclose(parallel[0], values.targets, atol=1.0e-10, rtol=0.0)
            parts.append(values.targets)
        net = combine_targets(np.stack(parts), 6, 1)[-1]
        np.testing.assert_allclose(net, np.asarray(parts).sum(0) / 6, atol=1.0e-10, rtol=0.0)
        assert abs(net).sum() <= len(parts) / 6.0 + 1.0e-8
        weights[str(code)] = net.tolist()
    return weights


def register_decision(t, trial, write):
    assert BEGIN <= t < STOP and t % 3600 == 0
    base, row, anchor = verify_signal(t)
    history_table = [material(h) for h in range(BEGIN, t, 3600)]
    weights = signal([*history_table, row], t)
    ledger = ROOT / "decisions" / f"{t}.json"
    earlier = [digest(ROOT / "witness" / f"{h}.json") for h in range(BEGIN, t, 3600)]
    if write and not ledger.exists():
        stamp = time.time_ns() // 1000000
        assert (t - 480) * 1000 <= stamp < t * 1000 and read(OBSERVATION / "witness" / f"{t}.json")[
            "received"
        ] <= stamp
        frozen(
            ledger,
            dict(issued=stamp, trial=trial, boundary=t, inputs=anchor, previous=earlier, targets=weights),
        )
    record = read(ledger)
    assert record["inputs"] == anchor and record["trial"] == trial and record["previous"] == earlier
    assert record["boundary"] == t and (t - 480) * 1000 <= record["issued"] < t * 1000
    assert set(weights) == set(record["targets"])
    for key, amount in weights.items():
        np.testing.assert_allclose(amount, record["targets"][key], atol=1.0e-10, rtol=0.0)
    return ledger, record, base, row


def witness(t, trial, issue):
    file, record, base, current = register_decision(t, trial, False)
    stamp = ROOT / "witness" / f"{t}.json"
    if issue and not stamp.exists():
        now = time.time_ns() // 1000000
        assert record["issued"] <= now < t * 1000
        frozen(stamp, dict(received=now, trial=trial, decision=digest(file), at=t))
    r = read(stamp)
    assert (
        record["issued"] <= r["received"] < t * 1000
        and r["at"] == t
        and r["trial"] == trial
        and r["decision"] == digest(file)
    )
    return record["targets"], base, current, digest(stamp)


def observed_depth(t, inputs):
    f = PRIMARY / "events" / str(t) / "market.json"
    market_snapshot = read(f)
    assert market_snapshot["boundary"] == t and set(market_snapshot["entries"]) == set(NAMES)
    books = []
    times = []
    available = []
    level = []
    for j, name in enumerate(NAMES):
        record = market_snapshot["entries"][name]
        book_receipt.validate(record, t, name, record["time"])
        book = record["book"]
        assert int(book["E"]) >= t * 1000 and t * 1000 <= record["time"] < (t + 90) * 1000
        rules = record["rules"]
        specs = [rules[k] for k in ("step", "minimum", "notional")]
        np.testing.assert_allclose(specs, inputs["lot"][:, j], rtol=0.0, atol=1.0e-9)
        books.append(book)
        times.append(record["time"] - t * 1000)
        available.append([sum(float(v[1]) for v in book[side]) for side in ["bids", "asks"]])
        level.append((float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2.0)
    return books, np.asarray(times), np.array(available), np.array(level), digest(f)


def depth_fill(t, book, plan, frame, inputs, cap, risk, depth):
    books, times, qty, mid, _ = depth
    known = frame.copy()
    known[:, 0] = mid
    base, exit_plan, want, budget = intents(t, book, plan, known, inputs, cap, risk)
    tick, minimum, notional = inputs["lot"]
    old = book.held
    held, _, _, grid, _ = volume_allocation.match_volume(
        old,
        want,
        tick,
        minimum,
        notional,
        budget,
        0.25,
        1.0,
        mid[:, None],
        qty[:, None, :],
        qty[:, None, :] * mid[:, None, None],
    )
    small = abs(held - old) < tick * 1.0e-7
    held[small] = old[small]
    trade = held - old
    np.testing.assert_allclose(trade, tick * grid[:, 0], atol=1.0e-6, rtol=1.0e-12)
    op, cl, rate, vol, level, _, last = frame.T
    price = np.zeros(20)
    reserve = np.zeros(20)
    for j in range(20):
        reserve[j] = allowance(abs(held[j]) * cl[j], cl[j], vol[j], level[j], 2.0, 7.5, 4.0)
        if small[j]:
            continue
        lots = int(grid[j, 0])
        assert lots and np.sign(lots) == np.sign(trade[j])
        size = round(lots * tick[j], 12)
        assert abs(size) <= qty[j, int(lots > 0)] + tick[j] * 1.0e-7
        slip = 2.0 * (1.0 + math.sqrt(abs(size) * mid[j] / max(1.0, 0.001 * vol[j])))
        price[j] = paper.executable(books[j], size, dict(spread=4.0, commission=7.5, slippage=slip))
        assert (price[j] - mid[j]) * trade[j] >= 0.0
    start = old * (op - last)
    motion = start + held * (cl - op)
    timing = trade * (mid - op)
    quote = trade * (price - mid)
    fee = abs(trade) * price * 0.00075
    carry = old * rate
    change = book.reserve - reserve
    net = motion - timing - quote - fee - carry + change
    reference = held * cl - old * last - trade * price - fee - carry + change
    np.testing.assert_allclose(net, reference, atol=1.0e-8, rtol=0.0)
    total = book.cash + net.sum()
    assert total > 0.0 and math.isfinite(total)
    now = Sleeve(float(total), held, reserve, exit_plan.restricted)
    stopped = abs(want - exit_plan.target) > tick * 1.0e-7
    active = ~small
    missing = abs(held - want) > tick * 1.0e-7
    stamp = np.where(active, t + times / 1000.0, 0.0)
    return now, np.column_stack(
        (
            old,
            base,
            exit_plan.target,
            want,
            held,
            trade,
            price,
            op,
            cl,
            motion,
            -timing,
            -quote,
            -fee,
            -carry,
            change,
            net,
            reserve,
            abs(held) * cl,
            stopped,
            active,
            missing,
            active,
            stamp,
            stamp,
        )
    )


def replay_one(t, books, portfolio, primary, row):
    rates, financing = funding(t)
    tape = history(t + 3600)
    frame = market(t, row, tape, history(t)[-1, :, 3], rates)
    depth = observed_depth(t, row)
    safety = primary["safety"]["8"]
    coins = []
    hours = []
    for lag in EXECUTIONS:
        cap = np.asarray(primary["capacities"][str(lag or 180)])
        for invest in SPEC["复投"]:
            control = None
            for code, scale, threshold, paired, label in SPEC["模型"]:
                key = (code, lag, invest)
                prev = books.get(key, initial())
                weights = np.array(portfolio[str(code)])
                if paired:
                    prices = frame[:, 0] if lag else depth[3]
                    capital = 0.98 * (prev.cash if invest else min(prev.cash, 10000.0))
                    weights = adjusted(
                        np.array(portfolio["13"]),
                        weights,
                        prev.held,
                        prices,
                        capital,
                        cap,
                        paired,
                        np.zeros(5),
                    )
                order = dict(
                    due=True, threshold=threshold, weights=weights, lag=lag or 180, safety=8, reinvest=invest
                )
                if lag:
                    result, data = settle_hour(t, prev, order, frame, row, cap, safety, tape)
                else:
                    result, data = depth_fill(t, prev, order, frame, row, cap, safety, depth)
                assert data.shape == (20, 24) and np.isfinite(data).all()
                books[key] = result
                if code == 13:
                    control = data
                assert control is not None
                base = books[13, lag, invest]
                np.testing.assert_allclose(data[:, 9:15].sum(1), data[:, 15], rtol=0.0, atol=1.0e-8)
                np.testing.assert_allclose(prev.held, data[:, 0], rtol=0.0, atol=1.0e-8)
                amount = data[:, 15].sum()
                increment = amount - control[:, 15].sum()
                assert abs(result.cash - prev.cash - amount) < 1.0e-7
                assert abs(result.reserve.sum() - data[:, 16].sum()) < 1.0e-7
                moved = abs(data[:, 5] - control[:, 5]) > row["lot"][0] * 1.0e-7
                changed = abs(data[:, 4] - control[:, 4]) > row["lot"][0] * 1.0e-7
                header = [t, *key]
                price_times = np.where(lag, 0.0, depth[1])
                traded_cash = data[:, 5] * data[:, 7] - data[:, 10] - data[:, 11]
                turnover = abs(traded_cash)
                np.testing.assert_allclose(data[:, 12], -turnover * 0.00075, atol=1.0e-8, rtol=0.0)
                ledger = (
                    result.held * frame[:, 1]
                    - prev.held * frame[:, 6]
                    - traded_cash
                    + data[:, 12]
                    + data[:, 13]
                    + prev.reserve
                    - result.reserve
                )
                np.testing.assert_allclose(data[:, 15], ledger, atol=1.0e-8, rtol=0.0)
                for j, name in enumerate(NAMES):
                    coins.append(
                        [
                            *header,
                            name,
                            weights[j],
                            *data[j],
                            control[j, 15],
                            data[j, 15] - control[j, 15],
                            int(moved[j]),
                            int(changed[j]),
                            price_times[j],
                            turnover[j],
                        ]
                    )
                hours.append(
                    [
                        *header,
                        prev.cash,
                        result.cash,
                        amount,
                        increment,
                        result.cash - 10000.0,
                        result.cash - base.cash,
                        *data[:, 9:15].sum(0),
                        int(moved.sum()),
                        int(changed.sum()),
                        int(data[:, 19].sum()),
                        int(data[:, 20].sum()),
                        int(data[:, 18].sum()),
                        data[:, 17].sum(),
                        (data[:, 4] * data[:, 8]).sum(),
                        turnover.sum(),
                        data[:, 16].sum(),
                    ]
                )
    link = dict(
        through=t + 3600,
        funding=financing,
        book=depth[4],
        bars=[digest(OBSERVATION / "tape" / str(s) / "receipt.json") for s in (t, t + 3600)],
    )
    return hours, coins, link


COLUMNS = {
    "coins": "起点 模型 延迟 复投 合约 权重 期初仓位 原始目标 退出约束 风险约束 期末仓位 成交量 成交参考价 开盘 收盘 行情 时点 价差滑点 手续费 资金费 退出准备变动 净收益 退出准备 总敞口 风险限制 成交 未完成 记录数 首次时间 末次时间 对照净收益 增量 成交差异 仓位差异 盘口毫秒 换手金额",
    "hours": "起点 模型 延迟 复投 期初 期末 净收益 增量 累计净收益 累计增量 行情 时点 价差滑点 手续费 资金费 退出准备变动 成交差异 仓位差异 合约成交数 未完成 风险限制 总敞口 净敞口 换手金额 退出准备",
    "summary": "模型 延迟 复投 小时 期末 净收益 增量 每小时净收益 每小时增量 最差小时 回撤率 成交差异 仓位差异 未完成 总敞口 净敞口 累计换手 退出准备",
}


def summarize(hours, coins, n):
    groups = sorted({tuple(v[1:4]) for v in hours})
    assert len(groups) == 30 and len(hours) == 30 * n and len(coins) == 600 * n
    summary = []
    for key in groups:
        data = np.array([v for v in hours if tuple(v[1:4]) == key])
        assert len(data) == n and np.all(np.diff(data[:, 0]) == 3600)
        np.testing.assert_allclose(data[1:, 4], data[:-1, 5], atol=1.0e-7, rtol=0.0)
        np.testing.assert_allclose(data[:, 6].cumsum(), data[:, 8], atol=1.0e-7, rtol=0.0)
        np.testing.assert_allclose(data[:, 7].cumsum(), data[:, 9], atol=1.0e-7, rtol=0.0)
        detail = [r for r in coins if tuple(r[1:4]) == key]
        assert len(detail) == 20 * n and abs(sum(x[21] for x in detail) - data[-1, 8]) < 1.0e-7
        assert abs(sum(x[31] for x in detail) - data[-1, 9]) < 1.0e-7
        curve = np.r_[10000.0, data[:, 5]]
        dd = np.max(1.0 - curve / np.maximum.accumulate(curve))
        last = data[-1]
        summary.append(
            [
                *key,
                n,
                *last[[5, 8, 9]],
                last[8] / n,
                last[9] / n,
                data[:, 6].min(),
                dd,
                int(data[:, 16].sum()),
                int(data[:, 17].sum()),
                int(data[:, 19].sum()),
                last[21],
                last[22],
                data[:, 23].sum(),
                last[24],
            ]
        )
    return dict(hours=hours, coins=coins, summary=summary)


def validate(folder, tables, write):
    checksums = {}
    for name, rows in tables.items():
        file = folder / (name + ".csv")
        head = COLUMNS[name].split()
        assert all(len(row) == len(head) for row in rows), name
        if write:
            write_csv(file, head, rows)
        with file.open(encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            assert next(reader) == head
            for a, b in zip(reader, rows, strict=True):
                for old, new in zip(a, b, strict=True):
                    if isinstance(new, str):
                        assert old == new
                    else:
                        assert math.isclose(float(old), float(new), rel_tol=1.0e-12, abs_tol=1.0e-8)
        checksums[file.name] = digest(file)
    return checksums


def settle(t, trial, write):
    assert BEGIN < t <= STOP and t % 3600 == 0 and time.time() >= t
    books = {}
    hours = []
    coins = []
    refs = []
    for boundary in range(BEGIN, t, 3600):
        panel, base, row, seen = witness(boundary, trial, False)
        totals, detail, link = replay_one(boundary, books, panel, base, row)
        refs.append(dict(**link, receipt=seen))
        hours.extend(totals)
        coins.extend(detail)
    tables = summarize(hours, coins, (t - BEGIN) // 3600)
    place = ROOT / "outcomes" / str(t)
    file = place / "report.json"
    if write and not file.exists():
        place.mkdir(parents=True, exist_ok=True)
        maps = validate(place, tables, True)
        frozen(file, dict(through=t, trial=trial, links=refs, tables=maps))
    assert read(file) == dict(through=t, trial=trial, links=refs, tables=validate(place, tables, False))
    print("六组轮换", utc(t), len(hours), len(coins), digest(file))
    print(
        [
            (r[0], r[1], round(r[5], 4), round(r[6], 4), r[11])
            for r in tables["summary"]
            if not r[2] and r[0] in (13, 52)
        ]
    )


def test(t):
    from pressure_forward_market import FIRST

    assert FIRST <= t < BEGIN
    wallets = {}
    totals = []
    detail = []
    samples = []
    for boundary in range(FIRST, t + 1, 3600):
        base, row, _ = verify_signal(boundary)
        samples.append(row)
        weights = signal(samples, boundary)
        hours, coins, sources = replay_one(boundary, wallets, weights, base, row)
        assert sources["through"] == boundary + 3600
        totals.extend(hours)
        detail.extend(coins)
    tables = summarize(totals, detail, len(samples))
    with TemporaryDirectory() as root:
        assert validate(Path(root), tables, True) == validate(Path(root), tables, False)
    print("公开历史行情验证完成", len(wallets), len(totals), len(detail))
    print(
        [
            (r[0], r[1], round(r[5], 4), round(r[6], 4))
            for r in tables["summary"]
            if not r[2] and r[0] in (13, 52)
        ]
    )


def run(mode, when):
    t = int(when)
    if mode == "test":
        test(t)
        return
    trial = register(mode == "register")
    if mode in ("register", "check"):
        print("注册已核实", trial)
    elif mode == "pre":
        mark, _, _, _ = register_decision(t, trial, True)
        print("方案已封存", utc(t), digest(mark))
    elif mode == "witness":
        print("登记已核实", utc(t), witness(t, trial, True)[-1])
    elif mode in ("after", "verify"):
        settle(t, trial, mode == "after")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
