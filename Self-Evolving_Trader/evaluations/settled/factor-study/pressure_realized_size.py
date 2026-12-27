from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.volume_allocation import match_volume
from pressure_engine import assigned, charge, allowance, reduce20
from pressure_matching_engine import simulate, adjusted, early_exit, guard_inventory
from pressure_reset_wealth import reset_span
from pressure_active_liquidity import (
    initialize,
    WEIGHTS,
    METHODS,
    LIMIT,
    RULES,
    STORAGE,
    VOLUME,
    view_at,
    DEST as BASE,
)
from pressure_audit import HOME, tab

PLAN = HOME / "transfer-pnl-79.json"
KEY = "bef20f22562c011c3060156f9eb33003cc9b4f0489849fe0e6e45fa9c84b3b9e"
SET = read(PLAN)["design"]
DIR = HOME / "transfer-pnl-79"
TRUTH = {}


def setup(n):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    initialize(n)
    proof = read(BASE / "proof.json")
    assert digest(BASE / "annual.csv") == proof["files"]["annual.csv"]
    a = tab(BASE / "annual.csv")
    selected = a[
        (a.参与率 == SET["参与率"]) & (a.高费 == 0) & a.策略.isin(SET["方案"]) & a.方案.isin(SET["比较"])
    ]
    for r in selected.itertuples():
        code = r.策略, r.起点, r.延迟, r.复投, r.年, r.递补, r.方案
        TRUTH[code] = r.期初, r.期末, r.交易成本, r.资金费
    assert len(TRUTH) == 288


def context(job, month):
    method, p, lag, flag, y, o = job
    ref = (y, o)
    universe = view_at(ref, 0.0068 if y == 2022 else 0.0)
    data, a, b = reset_span(universe, month)
    control = {25: 9, 43: 11, 52: 13, 53: 14}[method]
    target = WEIGHTS[y, o, 56][method][a:b]
    old = WEIGHTS[y, o, 56][control][a:b]
    fraction = SET["参与率"]
    depth = STORAGE[ref][3][lag, fraction][a:b]
    shock = STORAGE[ref][4][METHODS["预防"]][a:b]
    caps = VOLUME[y, o, lag, fraction][a:b]
    _, stride, turn, _, _ = METHODS["选项"][method]
    return data, old, target, depth, shock, caps, np.arange(a, b) % stride == p, turn


def calculate(job, case, capital, depths):
    data, old, target, depth, shock, caps, active, turn = depths
    _, mode, _, _, cash = RULES["规则"][METHODS["预防"]]
    deadline, speed, period, guard, _ = LIMIT["参数"][23]
    cfg = np.array([capital, 10000.0, job[3], *SET["费用"], 4.0, SET["参与率"], turn])
    out = simulate(
        data.hour,
        data.minute,
        data.exit,
        data.lot,
        data.spans,
        target,
        active,
        job[2] // 60,
        cfg,
        True,
        period,
        deadline,
        speed,
        guard,
        depth,
        shock,
        mode,
        cash,
        np.zeros(3),
        old,
        caps,
        case,
        np.zeros(5),
    )
    assert out[0] == 0, (job, case, capital, out[:3])
    return out[3], out[-1], out[-2]


def shadow(case, month, t, job, inputs, actual):
    data, old, desired, capacity, shock, market, active, threshold = inputs
    _, b = data.spans[month]
    assert active[t] and t < b - 1
    previous = actual[t, :, 9].copy()
    blocked = actual[t - 1, :, 8].astype(bool)
    equity = actual[t, 0, 11]
    units = 0.98 * (equity if job[3] else min(equity, 10000.0))
    step, least, order = data.lot[month]
    frame = data.hour[t]
    gross = reduce20(abs(previous * frame[:, 6]))
    prices = frame[:, 0]
    preferred = adjusted(old[t], desired[t], previous, prices, units, market[t], case, np.zeros(5))
    request = np.empty(20)
    assigned(frame, previous, units, preferred, step, least, order, threshold, request, True, True, gross)
    deadline, speed, period, tight, _ = LIMIT["参数"][23]
    early_exit(previous, request, b - t, deadline, speed, tight, period, capacity[t], step, least, blocked)
    _, kind, _, _, level = RULES["规则"][METHODS["预防"]]
    guard_inventory(previous, request, shock[t], prices, step, least, units, kind, level, np.zeros(3))
    inactive = frame[:, 5] <= 0.0
    assert (abs(request[inactive]) < 1.0e-8).all()
    start = np.where(inactive, 0.0, previous)
    offset = job[2] // 60
    series = data.minute[t, :, offset : offset + 15]
    target, execution, ends, _, _ = match_volume(
        start,
        request,
        step,
        least,
        order,
        units,
        0.25,
        SET["参与率"],
        series[:, :, 0],
        series[:, :, 1:3],
        series[:, :, 3:5],
    )
    small = abs(target - previous) < step * 1.0e-7
    target[small] = previous[small]
    change = target - previous
    close = frame[:, 1]
    cost = np.array(
        [
            charge(change[j], prices[j], execution[j], frame[j, 3], 2.0, 7.5)
            if abs(change[j] * prices[j]) > 1.0e-7
            else 0.0
            for j in range(20)
        ]
    )
    for j in np.flatnonzero(inactive):
        amount = abs(change[j] * prices[j])
        cost[j] = (
            allowance(amount, prices[j], frame[j, 3], frame[j, 4], 2.0, 7.5, 4.0) + amount * 0.002
            if amount > 1.0e-7
            else 0.0
        )
    reserve = np.array(
        [
            allowance(abs(target[j]) * close[j], close[j], frame[j, 3], frame[j, 4], 2.0, 7.5, 4.0)
            for j in range(20)
        ]
    )
    result = target * (close - prices) - cost - reserve
    if case == 3:
        np.testing.assert_allclose(request, actual[t, :, 0], atol=1.0e-6, rtol=0.0)
        np.testing.assert_allclose(target, actual[t, :, 1], atol=1.0e-6, rtol=0.0)
        np.testing.assert_allclose(cost, actual[t, :, 2], atol=1.0e-6, rtol=0.0)
    return request, target, result, cost, reserve, units


def episode(job):
    whole = context(job, -1)
    data, base, proposed, _, _, volume, active, _ = whole
    books = {}
    raw = {}
    checks = []
    for case in SET["比较"]:
        cash, final, fees, funding = TRUTH[(*job, case)]
        net, result, stats = calculate(job, case, cash, whole)
        error = np.max(abs(np.subtract([cash + net.sum(), stats[1], stats[2]], [final, fees, funding])))
        assert error < 1.0e-5
        checks.append([*job, case, len(net), error])
        books[case] = cash + np.r_[0.0, net.cumsum()[:-1]]
        raw[case] = result
    periods = []
    events = []
    for m, (a, b) in enumerate(data.spans):
        part = context(job, m)
        data_month = part[0]
        curves = {}
        for case in SET["比较"]:
            for bank in SET["比较"]:
                balance = books[bank][a]
                net, record, stats = calculate(job, case, balance, part)
                motion = net.sum() + stats[1] + stats[2]
                curves[case, bank] = np.array([net.sum(), motion, stats[1], stats[2]])
                if bank == case:
                    np.testing.assert_allclose(record[:, :, 1], raw[case][a:b, :, 1], rtol=0.0, atol=1.0e-6)
                    np.testing.assert_allclose(net, raw[case][a:b, :, 5].sum(1), rtol=0.0, atol=1.0e-6)
        old = curves[1, 1]
        now = curves[3, 3]
        behavior = (curves[3, 1] - old + now - curves[1, 3]) / 2.0
        funding = (now - curves[3, 1] + curves[1, 3] - old) / 2.0
        np.testing.assert_allclose(now - old, behavior + funding, atol=1.0e-7, rtol=0.0)
        periods.append(
            [
                *job,
                m + 1,
                len(data_month.clock),
                books[1][a],
                books[3][a],
                old[0],
                now[0],
                *(now - old),
                *behavior,
                *funding,
            ]
        )
        for t in range(a + 169, b - 1):
            if not active[t]:
                continue
            before = raw[3][t, :, 9]
            money = books[3][t]
            budget = 0.98 * (money if job[3] else min(money, 10000.0))
            op = data.hour[t, :, 0]
            matched = adjusted(base[t], proposed[t], before, op, budget, volume[t], 3, np.zeros(5))
            if np.sum(abs(matched - proposed[t])) <= 1.0e-8:
                continue
            actions = [shadow(code, m, t, job, whole, raw[3]) for code in (0, 1, 3)]
            inactive = data.hour[t, :, 5] <= 0.0
            for q in actions:
                assert np.all(q[1][inactive] == 0.0)
            reference = actions[0]
            for k, choice in zip((1, 3), actions[1:], strict=True):
                request, executed, net, cost, reserve, _ = choice
                amount = (abs(executed) - abs(reference[1])) * op
                growth = np.maximum(amount, 0.0).sum()
                reduced = np.maximum(-amount, 0.0).sum()
                expense = (reference[3] - cost).sum()
                exit_cost = (reference[4] - reserve).sum()
                pnl = net - reference[2]
                change = (executed - reference[1]) * (data.hour[t, :, 1] - op)
                assert abs(pnl.sum() - expense - exit_cost - change.sum()) < 1.0e-6
                j = int(abs(pnl).argmax())
                events.append(
                    [
                        *job,
                        int(data.clock[t]),
                        k,
                        money,
                        float(abs((request - reference[0]) * op).sum()),
                        growth,
                        reduced,
                        min(growth, reduced),
                        pnl.sum(),
                        change.sum(),
                        expense,
                        exit_cost,
                        data.symbols[t, j],
                        pnl[j],
                    ]
                )
    return periods, events, checks


def main(n):
    started = time.time()
    setup(n)
    pool = sorted(set(k[:-1] for k in TRUTH))
    outputs = {pool[0]: episode(pool[0])}
    print("基准", pool[0], time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as executor:
        tasks = {executor.submit(episode, k): k for k in pool[1:]}
        for f in as_completed(tasks):
            outputs[tasks[f]] = f.result()
            if len(outputs) % 24 == 0:
                print(len(outputs), time.time() - started, flush=True)
    months, events, control = ([row for k in pool for row in outputs[k][i]] for i in range(3))
    prefix = "策略 起点 延迟 复投 年 递补 "
    columns = " ".join(x + y for x in ["实际", "行为", "本金"] for y in ["净额", "价格", "支出", "资金费"])
    files = {}
    DIR.mkdir(parents=True, exist_ok=True)
    for label, fields, records in [
        ("months", "月份 小时 原权益 新权益 原净额 新净额 " + columns, months),
        (
            "actions",
            "时刻 动作 本金 目标变化 加大 缩小 实际转移 当时差 行情差 支出差 预计退出差 主要合约 该合约差",
            events,
        ),
        ("checks", "方案 小时 误差", control),
    ]:
        path = DIR / (label + ".csv")
        heads = (prefix + fields).split()
        assert all(len(row) == len(heads) for row in records)
        write_csv(path, heads, records)
        files[path.name] = digest(path)
    frozen(
        DIR / "proof.json",
        dict(script=digest(Path(__file__)), plan=KEY, tables=files, seconds=time.time() - started),
    )
    print(len(months), len(events), len(control), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
