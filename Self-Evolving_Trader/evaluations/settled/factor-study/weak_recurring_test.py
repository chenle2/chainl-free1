from __future__ import annotations
import math
import sys
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from sim.attribution import midpoint, account
from sim.book_receipt import save
from sim.paper import new_account, book_fill
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import advance, frozen, read
from sim.live_table import write
from sim.trader_outcomes import adjust
from capital_control import collect, check
from weak_recurrence import NOW, MEMBERS, SIGNAL, CASE, BOOK
from weak_recurrence_check import verify, KEY

BEFORE = NOW - 7200
ACTIONS = ("按计划持有", "本次减半", "本次退出", "此前减半后持有", "此前减半后再减半", "此前减半后退出")


def trim(state, source, stamp, event, option):
    current = state["positions"][SIGNAL]
    units = current["qty"]
    assert units > 0
    plan = state["forecasts"][-1]["allocation"]
    assert not plan["due"]
    cost = state["scenario"]["costs"]
    entry = event["entries"][SIGNAL]
    orders = {SIGNAL: entry}
    answer = adjust(
        {SIGNAL: units}, "focus" if option == 1 else "exit", [SIGNAL], orders, cost, plan["volume"], stamp
    )
    if answer is None:
        raise ValueError(f"{utc(stamp)} {SIGNAL} 可用深度或数量不足")
    remaining, cash, fees, count, _ = answer
    goal = remaining[SIGNAL]
    assert count == 1 and 0.0 <= goal < units
    price = midpoint(entry["book"])
    value = (units - goal) * price
    weight = goal * price / state["capital"]
    ratio = value / max(1.0, plan["volume"][SIGNAL] * 0.001)
    costs = dict(cost, slippage=cost["slippage"] * (1 + math.sqrt(ratio)))
    trade = book_fill(current, SIGNAL, goal, weight, entry["book"], costs, entry["time"])
    assert (
        trade
        and abs(trade["fee"] - fees) < 1e-7
        and abs(trade["quantity"] * trade["price"] + fees - cash) < 1.0e-7
    )
    sha = save(source, stamp, SIGNAL, entry["time"], entry["book"], entry["rules"])
    trade["book_sha256"] = sha
    state["trades"].append(trade)
    return [
        utc(stamp),
        entry["time"],
        units,
        goal,
        trade["quantity"],
        price,
        trade["price"],
        value,
        fees,
        trade["quantity"] * (trade["price"] - price),
        sha,
    ]


def one(end, uid, k, meta, events):
    path = BOOK / uid
    model = read(path / "model.json")
    state = new_account(model, meta["versions"][uid], meta["start"])
    cards = []
    times = []
    tags = []
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        for t, (event, decision, payment, terminal) in events.items():
            advance(state, source, uid, decision, event, payment, terminal)
            if t < BEFORE:
                continue
            if t == BEFORE and k >= 3:
                cards.append([uid, k, *trim(state, source, t, event, 1)])
            before = state["positions"][SIGNAL]["qty"]
            if t == NOW:
                initial = before
                if k % 3:
                    cards.append([uid, k, *trim(state, source, t, event, k % 3)])
                revised = state["positions"][SIGNAL]["qty"]
            if t < NOW:
                continue
            after = state["positions"][SIGNAL]["qty"]
            value = math.fsum(state["mark"]["nav"].values())
            times.append(
                [
                    uid,
                    k,
                    utc(t),
                    value,
                    before,
                    after,
                    int(not terminal and state["forecasts"][-1]["allocation"]["due"]),
                ]
            )
            tags.append(after)
        assert not any(z["invalid"] for z in state["hours"]) and len(times) == (end - NOW) // 3600 + 1
        if k == 0:
            check(state, read(path / "paper.json"), end)
        assets, total = account(source, state, NOW, end, events[NOW][0]["before"], events[end][0]["before"])
        net = times[-1][3] - times[0][3]
        assert abs(net - total.net) < 1.0e-6 and total.missing == 0
        note = [
            (e["ts"], e["quantity"], e["price"], e["fee"])
            for e in state["trades"]
            if e["symbol"] == SIGNAL and e["ts"] >= NOW * 1000
        ]
        signature = sha256(json.dumps([initial, tags, note], separators=(",", ":")).encode()).hexdigest()
        peak = 0.0
        risk = 0.0
        for row in times:
            balance = state["capital"] + row[3]
            peak = max(peak, balance)
            risk = max(risk, 100 * (1 - balance / peak))

        prices = total.price_pnl + total.spread
        total_cost = total.spread + total.fee + total.funding + total.reserve
        assert abs(prices - total_cost - net) < 1.0e-6
        start = times[0][3]
        result = [
            uid,
            k,
            ACTIONS[k],
            (end - NOW) // 3600,
            initial,
            revised,
            start,
            net,
            risk,
            assets[SIGNAL].net,
            net - assets[SIGNAL].net,
            prices,
            total.spread,
            total.fee,
            total.funding,
            total.reserve,
            signature,
        ]
        return result, cards, times


def run(end):
    verify()
    assert end in (NOW + 3600, NOW + 6 * 3600)
    meta, events, proof = collect(end)
    target = CASE / str(end)
    target.mkdir(exist_ok=True)
    rows = []
    details = []
    observations = []
    for uid in MEMBERS:
        group = []
        for k in range(len(ACTIONS)):
            r, orders, trajectory = one(end, uid, k, meta, events)
            details.extend(orders)
            observations.extend(trajectory)
            group.append(r)
        for k, r in enumerate(group):
            base = group[(k // 3) * 3]
            assert abs(base[6] - r[6]) < 1.0e-6
            change = r[7] - base[7]
            additional = r[8] - base[8]
            rows.append([*r, change, additional, int(change > 1.0e-7 and additional <= 1.0e-7)])
        print(uid, [(round(v[7], 4), round(v[8], 4)) for v in group], flush=True)

    assert len(rows) == 30 and len(details) == 35
    files = {}
    for name, header, values in [
        (
            "results",
            "账户 编号 方案 时长 期前数量 调整后数量 期初净收益 后续净收益 最大回撤 目标合约净收益 其他合约合计 中间价损益 点差滑点 手续费 资金费支出 平仓准备变化 目标合约持仓成交摘要 净增量 回撤变化 符合",
            rows,
        ),
        (
            "execution",
            "账户 编号 时间 交易时间戳 原数量 新数量 成交量 中间价 成交价 成交金额 手续费 点差滑点 盘口摘要",
            details,
        ),
        ("hourly", "账户 编号 时间 累计净收益 原策略调仓后数量 最终数量 原策略调仓", observations),
    ]:
        file = target / (name + ".csv")
        assert all(len(r) == len(header.split()) for r in values)
        write(file, header.split(), values)
        files[file.name] = digest(file)
    observed = [r for r in rows if r[1] == 4]
    assert len(observed) == 5
    agreement = sum(r[-1] for r in observed)
    arms = len(set(r[16] for r in observed))
    assert not any(r[4] < 0 or r[5] < 0 or r[5] > r[4] for r in rows)
    record = dict(
        design=KEY,
        from_time=NOW,
        through=end,
        source=digest(Path(__file__)),
        events=proof,
        items=files,
        policy="再次减半相对不追加操作",
        cases=1,
        accounts=len(observed),
        passed=agreement,
        active_paths=arms,
    )
    frozen(target / "verification.json", record)
    print("同一事件", end, arms, agreement, [round(r[-3], 4) for r in observed])


if __name__ == "__main__":
    run(int(sys.argv[1]))
