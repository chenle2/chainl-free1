from __future__ import annotations
from pathlib import Path
import sys
import math
from collections import Counter
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.live_table import write
from sim.attribution import account
from sim.paper import closing_books
from sim.forward_report import LABELS

ROOT = Path("evaluations/live")
SOURCE = ROOT / "forward"
DESK = ROOT / "forward-desk"
HOUR = 3600
KEYS = ("direction", "selection", "size", "spread", "fee", "funding", "reserve", "pnl")
OUT = DESK / "time-scales"
LABELS_CN = "市场方向 选币 仓位分配 价差滑点影响 手续费影响 资金费影响 平仓成本变化影响 净收益"


def bjt(t):
    return utc(t + 28800)[:16].replace("T", " ")


def signed(path, refs):
    refs[str(path)] = digest(path)
    return read(path)


def compare(row, a, b, summary, account_id, plans, cap):
    details = summary[account_id]
    checkpoints = [details[i] for i in range(a, b, HOUR)]
    frame = [h for h in row["hours"] if a <= h["start"] < b]
    assert len(frame) == len(checkpoints) == (b - a) // HOUR and not any(z["invalid"] for z in frame)
    changes = {s: math.fsum(h["pnl"][s] for h in frame) for s in row["positions"]}
    totals = [math.fsum(r[key] for r in checkpoints) for key in KEYS]
    mid = math.fsum(totals[:3])
    costs = math.fsum(totals[3:-1])
    assert abs(totals[-1] - mid - costs) < 1.0e-6 and abs(totals[-1] - math.fsum(changes.values())) < 1.0e-6
    orders, transaction = account(
        SOURCE / account_id, row, a, b, closing_books(SOURCE, a), closing_books(SOURCE, b)
    )
    assert not transaction.missing and abs(transaction.net - totals[-1]) < 1.0e-6
    assert abs(transaction.price_pnl + transaction.spread - mid) < 1.0e-6
    assert (
        abs(costs + transaction.spread + transaction.fee + transaction.funding + transaction.reserve) < 1.0e-6
    )
    for k, item in orders.items():
        assert abs(changes[k] - item.net) < 1e-6
    nav = peak = cap
    low = high = draw = 0.0
    first_positive = None
    for r in checkpoints:
        nav += r["pnl"]
        peak = max(peak, nav)
        draw = max(draw, 100 * (1.0 - nav / peak))
        high = max(high, nav - cap)
        low = min(low, nav - cap)
        if nav > cap + 1.0e-7 and first_positive is None:
            first_positive = (r["end"] - a) // HOUR
    favorable = max(changes, key=changes.get)
    adverse = min(changes, key=changes.get)
    reversed_movement = bool(mid > 1.0e-7 and totals[-1] < -1.0e-7)
    stage = plans[a]["targets"][account_id]
    full = stage["stride"]
    covered = (b - a) // HOUR
    labels = "本轮已完成" if covered == full else "途中观察"
    assert covered <= full
    return [
        LABELS[account_id],
        account_id,
        bjt(a),
        bjt(b),
        full,
        covered,
        labels,
        *totals,
        totals[-1] / covered,
        mid,
        costs,
        int(reversed_movement),
        transaction.count,
        low,
        high,
        draw,
        first_positive,
        checkpoints[0]["market"],
        checkpoints[-1]["market"],
        favorable if changes[favorable] > 0 else "",
        max(changes[favorable], 0.0),
        adverse if changes[adverse] < 0 else "",
        min(changes[adverse], 0.0),
    ]


def summarize(stop):
    refs = {}
    trial = signed(SOURCE / "trial.json", refs)
    start = trial["start"]
    assert start < stop <= trial["end"] and stop % HOUR == 0
    data = signed(ROOT / f"forward-diagnosis/snapshots/{stop}/summary.json", refs)
    ranking = signed(ROOT / f"forward-review/snapshots/{stop}/summary.json", refs)
    assert data["trial"] == ranking["trial"] == digest(SOURCE / "trial.json")
    assert data["through"] == ranking["through"] == stop
    signed(SOURCE / f"audits/{stop}.json", refs)
    ids = {r["id"]: r for r in ranking["rows"]}
    plans = {}
    for t in range(start, stop, HOUR):
        f = SOURCE / f"events/{t}/decision.json"
        plan = signed(f, refs)
        signed_receipt = signed(SOURCE / f"witness/{t}.json", refs)
        assert (
            signed_receipt["decision"] == digest(f)
            and plan["issued_ms"] <= signed_receipt["received"] < 1000 * t
        )
        assert plan["input_end"] == t - HOUR
        plans[t] = plan
    summary = {uid: {v["start"]: v for v in data["rows"] if v["account"] == uid} for uid in ids}
    rows = []
    deadlines = []
    grouped = []
    clocks = []
    for uid in ids:
        folder = SOURCE / uid
        state = read(folder / "paper.json")
        model = signed(folder / "model.json", refs)
        assert trial["versions"][uid] == digest(folder / "model.json") == state["model"]
        starts = [t for t in plans if plans[t]["targets"][uid]["due"]]
        period = plans[start]["targets"][uid]["stride"]
        assert starts == list(range(start, stop, HOUR * period))
        original = model["spec"]["members"][0]
        choice = model.get("direction", {}).get("config", {}).get("horizon")
        clocks.append(
            [
                uid,
                original.get("lookback"),
                period,
                choice,
                original.get("switch"),
                model.get("market_cycle", {}).get("days"),
                model["lag_hours"],
                len(starts),
            ]
        )
        net = 0.0
        for a in starts:
            end = min(a + period * HOUR, stop)
            label = plans[a]["targets"][uid]
            assert label["stride"] == period
            periods = []
            for h in range(1, (end - a) // 3600 + 1):
                r = compare(state, a, a + HOUR * h, summary, uid, plans, trial["capital"])
                rows.append(r)
                periods.append(r)
            first = periods[0]
            final = periods[-1]
            net += final[14]
            first_change = next((r[5] for r in periods[1:] if r[14] * first[14] < -1.0e-8), None)
            complete = final[5] == period
            valid = int(complete)
            reason = "到期" if complete else "观察未满"
            deadlines.append(
                [
                    LABELS[uid],
                    uid,
                    bjt(a),
                    bjt(a + period * HOUR),
                    period,
                    len(periods),
                    reason,
                    first[14],
                    periods[2][14] if len(periods) >= 3 else None,
                    periods[5][14] if len(periods) >= 6 else None,
                    final[14],
                    first_change,
                    int(first[14] * final[14] < -1.0e-8) if complete else None,
                    valid,
                ]
            )
            grouped.append([uid, a, end, net])
        assert abs(net - ids[uid]["net"]) < 1e-6
    return refs, rows, deadlines, clocks, grouped


def write_table(dest, name, cols, rows):
    file = dest / (name + ".csv")
    labels = cols.split()
    assert all(len(row) == len(labels) for row in rows), (name, len(labels), len(rows[0]))
    write(file, labels, [[round(v, 8) or 0.0 if isinstance(v, float) else v for v in row] for row in rows])
    return file.name, digest(file)


def main(t):
    proofs, history, marks, clocks, balances = summarize(t)
    dest = OUT / str(t)
    dest.mkdir(exist_ok=True, parents=True)
    assert len(history) == 18 * ((t - 1798336800) // HOUR)
    ledger = {}
    for uid, begin, end, net in balances:
        ledger[uid] = net
    assert len(ledger) == 18
    table = dict(
        [
            write_table(
                dest,
                "attribution",
                "策略 编号 调仓起点北京时间 估值北京时间 调仓间隔 经过小时 阶段 "
                + LABELS_CN
                + " 每小时净收益 中间价损益 成本和资金费影响 费用后转亏 成交数 最低累计 最高累计 最大回撤 首次盈利小时 起点状态 末个时段起始状态 最大正贡献合约 正贡献 最大负贡献合约 负贡献",
                history,
            ),
            write_table(
                dest,
                "cycles",
                "策略 编号 决策生效北京时间 下一调仓北京时间 计划时长 已经过小时 状态 第一小时累计 第三小时累计 第六小时累计 观察截止累计 首次异号小时 完整周期是否与首小时异号 是否到期",
                marks,
            ),
            write_table(
                dest,
                "horizons",
                "策略编号 因子回看小时 调仓周期小时 方向标签小时 状态更新小时 比较BTC日数 数据滞后小时 调仓计划数",
                clocks,
            ),
        ]
    )
    evaluated = [r for r in marks if r[13]]
    aggregate = Counter((r[2], r[4]) for r in evaluated)
    frozen(
        dest / "verified.json",
        dict(
            start=1798336800,
            through=t,
            inputs=proofs,
            code=digest(Path(__file__)),
            files=table,
            recorded=len(history),
            achieved=len(evaluated),
            pending=len(marks) - len(evaluated),
            opposite=sum(r[12] for r in evaluated),
            buckets=len(aggregate),
        ),
    )
    print(len(history), len(evaluated), len(marks) - len(evaluated), sum(r[12] for r in evaluated), aggregate)
    print(
        [
            (r[1], round(r[14], 5), round(r[16], 5), round(r[17], 5))
            for r in history
            if r[5] == r[4] and r[1] in ("ridge-short", "regime-half", "relative-ratio-buffer", "equal-long")
        ]
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
