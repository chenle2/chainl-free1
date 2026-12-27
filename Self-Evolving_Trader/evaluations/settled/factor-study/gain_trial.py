from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import math
from sim.attribution import account, midpoint
from sim.paper import new_account, book_fill
from sim.book_receipt import validate, save
from sim.basket import utc
from sim.group_ledger import read, frozen, advance
from sim.live_table import write
from sim.regime_observation import digest
from gain_proposal import KEY, FILE, SPEC, DIR, BOOK, OPEN, TARGET, verify, facts
from sizing_forward import verify as limits
from paired_live import verify_plan
from capital_control import collect

SEAL = "e68eab433954584525b1fce6cd9c43ac13d65ea1e8efd30a87c50d9aac927e7c"


def measurements(stop):
    ticket = verify()
    rule = read(SPEC)["design"]
    assert digest(FILE) == SEAL and digest(SPEC) == KEY
    assert stop in (TARGET, *[TARGET + h * 3600 for h in rule["checks"]])
    info = {"limits": limits(), "sides": verify_plan(OPEN)}
    _, tape, proof = collect(stop)
    if stop == TARGET:
        folder = BOOK / f"events/{TARGET}"
        tape[TARGET] = tape[TARGET][0], read(folder / "decision.json"), read(folder / "funding.json"), False
        for name in ("decision.json", "funding.json"):
            proof[str(TARGET)][name] = digest(folder / name)
    assert ticket["issued"] < tape[TARGET][1]["issued_ms"] < TARGET * 1000
    signatures = {}
    base = {}
    for group, idx, record, lots, moves, net in facts(stop):
        signatures[str(record)] = digest(record)
        name = group + "-" + idx
        assert ticket["books"][name]["initial"] == lots
        base[name] = net
    assert len(base) == 19 and set(base) == set(ticket["books"])
    return ticket, rule, info, tape, proof, base, signatures


def move(key, group, state, market, destination, arm, adjustment):
    initial = group["initial"]
    action = group["plans"][arm]
    orders = []
    allocation = state["forecasts"][-1]["allocation"]
    assert not allocation["due"]
    rules = state["scenario"]["costs"]
    mark = market["entries"]
    for s, pos in state["positions"].items():
        origin = pos["qty"]
        assert abs(origin - initial.get(s, 0.0)) < 1.0e-7
        if s not in action:
            continue
        desired = action[s]
        assert abs(desired) < abs(origin) and origin * desired >= 0.0
        entry = mark[s]
        book = entry["book"]
        contract = entry["rules"]
        timestamp = entry["time"]
        validate(entry, adjustment, s, timestamp)
        assert adjustment * 1000 <= book["E"] and timestamp < (adjustment + 120) * 1000
        quantity = abs(desired - origin)
        lots = quantity / contract["step"]
        assert abs(lots - round(lots)) < 1.0e-6 and quantity + 1.0e-9 >= contract["minimum"]
        mid = midpoint(book)
        value = quantity * mid
        pressure = value / max(1.0, allocation["volume"][s] * 0.001)
        costs = dict(rules, slippage=rules["slippage"] * (1.0 + math.sqrt(pressure)))
        ticket = book_fill(pos, s, desired, desired * mid / state["capital"], book, costs, timestamp)
        assert ticket and abs(ticket["quantity"] + origin - desired) < 1.0e-7
        ticket["book_sha256"] = save(destination, adjustment, s, timestamp, book, contract)
        state["trades"].append(ticket)
        orders.append(
            [
                key,
                arm,
                s,
                timestamp,
                origin,
                desired,
                ticket["quantity"],
                mid,
                ticket["price"],
                value,
                ticket["fee"],
                (ticket["price"] - mid) * ticket["quantity"],
                ticket["book_sha256"],
            ]
        )
    return orders


def trial(key, arm, stop, control, opening, adjustment):
    record, instruction, profiles, tape, _, baseline, _ = control
    group = record["books"][key]
    config = profiles[group["group"]]["pairs"][str(group["index"])]
    state = new_account(read(BOOK / "ridge-short/model.json"), SEAL, opening)
    track = []
    with TemporaryDirectory() as folder:
        place = Path(folder)
        for t in range(opening, stop + 1, 3600):
            market, sig, payment, terminal = tape[t]
            decision = None
            if not terminal:
                old = sig["targets"]["ridge-short"]
                assert old["due"] == (t == opening)
                allocation = dict(old, reinvest=False, weights=config["allocation"])
                decision = dict(sig, targets={key: allocation})
            advance(state, place, key, decision, market, payment, terminal)
            if t < adjustment:
                continue
            if t == adjustment:
                orders = move(key, group, state, market, place, arm, adjustment)
                net = sum(
                    p["qty"] * midpoint(market["entries"][s]["book"]) for s, p in state["positions"].items()
                )
            nav = math.fsum(state["mark"]["nav"].values())
            track.append([key, arm, utc(t), nav])
        assert not state["invalid"] and not any(r["invalid"] for r in state["hours"])
        if arm == 0:
            assert abs(nav - baseline[key]) < 1.0e-6
        change = nav - track[0][3]
        parts = [0.0] * 5
        if stop > adjustment:
            legs, ledger = account(
                place, state, adjustment, stop, tape[adjustment][0]["before"], tape[stop][0]["before"]
            )
            assert ledger.missing == 0 and abs(ledger.net - change) < 1.0e-6
            parts = [
                ledger.price_pnl + ledger.spread,
                -ledger.spread,
                -ledger.fee,
                -ledger.funding,
                -ledger.reserve,
            ]
            assert abs(sum(row.net for row in legs.values()) - change) < 1.0e-6
        assert abs(sum(parts) - change) < 1.0e-6
    peak = risk = 0.0
    for mark in track:
        equity = 10000.0 + mark[-1]
        peak = max(peak, equity)
        risk = max(risk, 100.0 * (1.0 - equity / peak))
    table = [
        key,
        arm,
        instruction["arms"][arm],
        int(group["eligible"]),
        (stop - adjustment) // 3600,
        track[0][-1],
        sum(v[9] for v in orders),
        len(orders),
        net,
        change,
        risk,
        *parts,
        nav,
        nav / ((stop - opening) // 3600),
    ]
    return table, orders, track


def compare(name, observations, orders, stop, adjustment):
    old, single, long, combined, spread, cover = observations
    assert old[6] == 0 and all(abs(r[5] - old[5]) < 1.0e-6 for r in observations)
    for left, right in ((1, 3), (2, 4), (5, 3), (5, 4)):
        wanted = 1 if left in (1, 2) else -1

        def trades(index):
            return [ticket[2:] for ticket in orders[index] if ticket[4] * wanted > 0]

        assert trades(left) == trades(right)
    assert abs(combined[6] - single[6] - cover[6]) < 1.0e-6 and abs(spread[6] - long[6] - cover[6]) < 1.0e-6
    approved = single[6] > 1.0e-8 and long[6] > 1.0e-8 and cover[6] > 1.0e-8
    gap = 100.0 * abs(single[6] - long[6]) / max(1.0e-8, single[6])
    delta = combined[9] - old[9]
    rank = combined[9] - spread[9]
    direct = single[9] - old[9]
    across = long[9] - old[9]
    short = cover[9] - old[9]
    extra = delta - direct - short
    extra_spread = spread[9] - old[9] - across - short
    assert (
        abs(delta - combined[16] + old[16]) < 1.0e-6
        and abs(rank - direct + across - extra + extra_spread) < 1.0e-6
    )
    risk = combined[10] - old[10]
    accepted = (
        int(approved and gap <= 1 and delta > 1.0e-7 and rank > 1.0e-7 and risk <= 1.0e-8)
        if stop > adjustment
        else None
    )
    return [
        name,
        single[6],
        long[6],
        cover[6],
        gap,
        old[8],
        combined[8],
        spread[8],
        direct,
        across,
        short,
        delta,
        rank,
        extra,
        extra_spread,
        risk,
        accepted,
        int(approved),
    ]


def clean(row):
    return [round(v, 8) or 0.0 if isinstance(v, float) else v for v in row]


def run(stop):
    setup = measurements(stop)
    plan, rule, _, _, proof, _, baseline = setup
    rows = []
    tickets = []
    marks = []
    contrasts = []
    failures = []
    for name, description in plan["books"].items():
        options = []
        orders = {}
        for variant in range(6):
            try:
                item, ledger, path = trial(name, variant, stop, setup, OPEN, TARGET)
            except ValueError as e:
                if "深度不足" not in str(e) or not variant:
                    raise
                failures.append([name, variant, str(e)])
                continue
            rows.append(item)
            tickets.extend(ledger)
            marks.extend(path)
            options.append(item)
            orders[variant] = ledger
        if not description["eligible"]:
            assert len(options) == 6 and len({row[16] for row in options}) == 1 and not any(orders.values())
        elif len(options) == 6:
            contrasts.append(compare(name, options, orders, stop, TARGET))
    assert len(rows) + len(failures) == 114
    dest = DIR / str(stop)
    dest.mkdir(exist_ok=True)
    files = {}
    for key, names, entries in [
        (
            "accounts",
            "账户 编号 方案 触发 后续小时 干预前累计 成交额 成交数 干预后净持仓 后续收益 后续回撤 中间价损益 价差滑点影响 手续费影响 资金费影响 平仓准备影响 全程净收益 全程每小时净收益",
            rows,
        ),
        (
            "fills",
            "账户 编号 合约 毫秒 原持仓 调整后持仓 交易数量 中间价 成交价 成交额 手续费 价差滑点 盘口摘要",
            tickets,
        ),
        ("trajectory", "账户 编号 时点UTC 自建仓累计净收益", marks),
        (
            "contrast",
            "账户 指定减多金额 分散减多金额 减空金额 多头差距百分比 原净持仓 双侧指定净持仓 双侧分散净持仓 单独指定增量 单独分散增量 单独减空增量 双侧对原计划增量 双侧对分散增量 指定交互影响 分散交互影响 对原计划回撤差 符合 有效成交",
            contrasts,
        ),
        ("failures", "账户 编号 缺失原因", failures),
    ]:
        target = dest / (key + ".csv")
        assert all(len(v) == len(names.split()) for v in entries)
        write(target, names.split(), [clean(v) for v in entries])
        files[target.name] = digest(target)
    if stop > TARGET:
        assert digest(DIR / str(TARGET) / "fills.csv") == files["fills.csv"]
    first = next((clean(v) for v in contrasts if v[0] == rule["main"]), None)
    outcome = dict(
        through=stop,
        decision=TARGET,
        prior=SEAL,
        design=KEY,
        code=digest(Path(__file__)),
        ledger=baseline,
        history=proof,
        tables=files,
        primary=first,
        complete=stop == rule["until"],
        cases=len(contrasts),
        issues=len(failures),
        passed=sum(v[-2] or 0 for v in contrasts),
    )
    frozen(dest / "verification.json", outcome)
    print(len(rows), len(contrasts), len(failures), outcome["passed"], first)
    print([(r[1], round(r[16], 4), round(r[9], 4), round(r[10], 5)) for r in rows if r[0] == rule["main"]])


if __name__ == "__main__":
    run(int(sys.argv[1]))
