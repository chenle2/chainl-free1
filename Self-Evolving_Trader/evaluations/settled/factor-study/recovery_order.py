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
from breadth_review import (
    DIR,
    FILE,
    DESIGN,
    KEY,
    BOOK,
    TARGET,
    OPEN,
    DEST,
    ROOT,
    verify,
    verify_plan,
    marked,
    records,
)
from capital_control import collect

SEAL = "1fd13c644695883a8130a18c580a81fed3570391db13e4ab277be226b094f53b"


def measurements(stop):
    ticket = marked()
    instruction = read(DESIGN)["design"]
    assert digest(FILE) == SEAL and digest(DESIGN) == KEY
    assert stop in [TARGET, *[TARGET + h * 3600 for h in instruction["look"]]]
    proposals = {"limits": verify(), "sides": verify_plan(OPEN)}
    _, tape, proof = collect(stop)
    if stop == TARGET:
        current = BOOK / f"events/{TARGET}"
        tape[TARGET] = tape[TARGET][0], read(current / "decision.json"), read(current / "funding.json"), False
        for key in ("decision.json", "funding.json"):
            proof[str(TARGET)][key] = digest(current / key)
    assert ticket["time"] < tape[TARGET][1]["issued_ms"] < TARGET * 1000
    info = {}
    signatures = {}
    for group, ledger, evidence in [
        ("limits", DEST / str(stop) / "accounts.csv", "outcome.json"),
        ("sides", ROOT / f"{OPEN}-{stop}/summary.csv", "evidence.json"),
    ]:
        report = ledger.parent / evidence
        assert read(report)["files"][ledger.name] == digest(ledger)
        signatures[str(report)] = digest(report)
        for r in records(ledger):
            info[group + "-" + r[0]] = float(r[3])
    assert len(info) == 19 and set(info) == set(ticket["books"])
    return ticket, instruction, proposals, tape, proof, info, signatures


def move(key, group, state, market, destination, arm):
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
        validate(entry, TARGET, s, timestamp)
        assert TARGET * 1000 <= book["E"] and timestamp < (TARGET + 120) * 1000
        quantity = abs(desired - origin)
        lots = quantity / contract["step"]
        assert abs(lots - round(lots)) < 1.0e-6 and quantity + 1.0e-9 >= contract["minimum"]
        mid = midpoint(book)
        value = quantity * mid
        pressure = value / max(1.0, allocation["volume"][s] * 0.001)
        costs = dict(rules, slippage=rules["slippage"] * (1.0 + math.sqrt(pressure)))
        ticket = book_fill(pos, s, desired, desired * mid / state["capital"], book, costs, timestamp)
        assert ticket and abs(ticket["quantity"] + origin - desired) < 1.0e-7
        ticket["book_sha256"] = save(destination, TARGET, s, timestamp, book, contract)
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


def trial(key, arm, stop, control):
    record, instruction, profiles, tape, _, baseline, _ = control
    group = record["books"][key]
    config = profiles[group["group"]]["pairs"][str(group["index"])]
    state = new_account(read(BOOK / "ridge-short/model.json"), SEAL, OPEN)
    track = []
    with TemporaryDirectory() as folder:
        place = Path(folder)
        for t in range(OPEN, stop + 1, 3600):
            market, sig, payment, terminal = tape[t]
            decision = None
            if not terminal:
                old = sig["targets"]["ridge-short"]
                assert old["due"] == (t == OPEN)
                allocation = dict(old, reinvest=False, weights=config["allocation"])
                decision = dict(sig, targets={key: allocation})
            advance(state, place, key, decision, market, payment, terminal)
            if t < TARGET:
                continue
            if t == TARGET:
                orders = move(key, group, state, market, place, arm)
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
        if stop > TARGET:
            legs, ledger = account(
                place, state, TARGET, stop, tape[TARGET][0]["before"], tape[stop][0]["before"]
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
        instruction["actions"][arm],
        int(group["active"]),
        (stop - TARGET) // 3600,
        track[0][-1],
        sum(v[9] for v in orders),
        len(orders),
        net,
        change,
        risk,
        *parts,
    ]
    return table, orders, track


def run(stop):
    controls = measurements(stop)
    source, _, _, _, proof, _, baseline = controls
    rows = []
    all_orders = []
    trajectory = []
    comparisons = []
    failed = []
    for name, details in source["books"].items():
        candidates = {}
        for arm in range(5):
            try:
                entry, orders, track = trial(name, arm, stop, controls)
            except ValueError as err:
                if "深度不足" not in str(err) or not arm:
                    raise
                failed.append([name, arm, str(err)])
                continue
            rows.append(entry)
            all_orders.extend(orders)
            trajectory.extend(track)
            candidates[arm] = entry
        if not details["active"]:
            assert len(candidates) == 5 and len(set(r[9] for r in candidates.values())) == 1
            continue
        if len(candidates) != 5:
            continue
        original, half, neutral, across, cash = [candidates[x] for x in range(5)]
        assert original[6] == 0 and half[6] > 0 and across[6] > 0
        gap = abs(half[6] - across[6]) / half[6]
        advantage = half[9] - original[9]
        spread = half[9] - across[9]
        limit = half[10] - original[10]
        positive = (
            int(advantage > 1.0e-7 and spread > 1.0e-7 and gap <= 0.01 and limit <= 1.0e-8)
            if stop > TARGET
            else None
        )
        comparisons.append(
            [
                name,
                original[8],
                half[8],
                neutral[8],
                across[8],
                half[6],
                across[6],
                100 * gap,
                advantage,
                spread,
                neutral[9] - original[9],
                cash[9] - original[9],
                limit,
                positive,
            ]
        )
    assert len(rows) + len(failed) == 95
    directory = DIR / str(stop)
    directory.mkdir(exist_ok=True)
    files = {}
    for name, header, body in [
        (
            "accounts",
            "账户 编号 方案 具备条件 小时 期初净值变化 减仓额 成交数 调整后净持仓 后续收益 回撤 中间价损益 成交价差滑点影响 手续费影响 资金费影响 平仓准备影响",
            rows,
        ),
        (
            "comparison",
            "账户 原净持仓 减半后 净空降至零后 等额缩减后 指定减仓额 分散减仓额 偏差百分比 相对维持增量 相对分散增量 净空降至零增量 全平增量 回撤变化 符合",
            comparisons,
        ),
        (
            "orders",
            "账户 编号 合约 毫秒 原持仓 调整后持仓 数量 中间价 成交价 减仓额 手续费 价差滑点 盘口摘要",
            all_orders,
        ),
        ("clock", "账户 编号 时间 净收益", trajectory),
        ("missing", "账户 编号 缺失原因", failed),
    ]:
        f = directory / (name + ".csv")
        assert all(len(r) == len(header.split()) for r in body)
        write(
            f, header.split(), [[round(v, 9) or 0.0 if isinstance(v, float) else v for v in r] for r in body]
        )
        files[f.name] = digest(f)
    if stop > TARGET:
        assert digest(DIR / f"{TARGET}/orders.csv") == files["orders.csv"]
    first = next((r for r in comparisons if r[0] == "limits-0"), None)
    record = dict(
        design=KEY,
        initial=SEAL,
        source=digest(Path(__file__)),
        from_time=TARGET,
        until=stop,
        history=proof,
        ledger=baseline,
        tables=files,
        profiles=len(comparisons),
        success=sum(z[-1] or 0 for z in comparisons),
        failed=len(failed),
        primary=first,
    )
    frozen(directory / "receipt.json", record)
    print("核对", utc(stop), len(rows), len(comparisons), len(failed), record["success"])
    print("主判断", first)
    print([(r[1], round(r[9], 3), round(r[10], 5)) for r in rows if r[0] == "limits-0"])


if __name__ == "__main__":
    run(int(sys.argv[1]))
