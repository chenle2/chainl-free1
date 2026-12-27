from __future__ import annotations
import time
import sys
from pathlib import Path
from dataclasses import fields, replace
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.entry_filter import FlowHistory
from sim.holding_filter import InterestHistory
from sim.portfolio_rotation import selected_targets, combine_targets, RiskSignal
from sim.rotation_strategy import profile, turnover, allocated_shorts, guarded_amounts, delivery_policy
from sim.volume_allocation import match_volume
from sim.exit_capacity import estimate_capacity, exit_rule
from pressure_recent_sources import collect, DEST, STOP, BEGIN, KEY, PLAN, NAMES
from pressure_forward_market import CONFIG, ROOT
from pressure_forward_account import initial, Sleeve, market, settle_hour, funding
from pressure_forward_rotation import risk_at, material
from pressure_six_paper import signal
from pressure_engine import assigned, charge, allowance


def scheme(code):
    if code in (9, 43, 52, 53):
        return profile(code)
    active = profile(52)
    assert code in (13, 105)
    return replace(active, turnover=replace(active.turnover, strength=0.25 if code == 105 else 0.0))


def allocation(data, code, first, last):
    view, _, observed, _, spot, _, decision = data[:7]
    offset = 5 + first
    until = 5 + last
    source = replace(decision, **{f.name: getattr(decision, f.name)[offset:until] for f in fields(decision)})
    policy = scheme(code)
    times = BEGIN + np.arange(first, last) * 3600
    loc = np.arange(times[0] - 26 * 3600, times[-1] - 3600, 3600)
    observed_now = observed[offset : until + 24, :, 0]
    interest = InterestHistory(loc, observed_now)
    held = selected_targets(times, source, interest, policy.holding)
    hourly = held.expansion
    p = view.panel
    k = int(np.searchsorted(p.time, times[-1] - 3600))
    i = k - len(times) - 168
    flow = FlowHistory(
        p.time[i:k],
        p.volume[i:k],
        p.buy[i:k],
        spot[offset : until + 168, :, 0],
        spot[offset : until + 168, :, 1],
    )
    assert np.array_equal(flow.time[-len(times) :] + 7200, times)
    values, ok = turnover(observed_now[24:], flow, view.live[k - len(times) : k], policy)
    if policy.tilt_before_netting:
        targets = combine_targets(allocated_shorts(hourly, values, ok, policy.turnover), 6, policy.interval)
    else:
        combined = combine_targets(hourly, 6, policy.interval)
        targets = allocated_shorts(combined, values, ok, policy.turnover)
    assert abs(targets).max() <= 0.25000001 and abs(targets).sum(1).max() <= 1.00000001
    return targets, held.blocked, held.expansion_exit


def check_locked(data):
    n = (STOP - BEGIN) // 3600
    tests = []
    for first, t in [(n - 2, STOP - 7200), (n - 1, STOP - 3600), (n, STOP)]:
        states = [material(cur) for cur in range(t, STOP + 1, 3600)]
        benchmarks = signal(states, STOP)
        for code in (13, 52, 53, 105):
            orders, _, _ = allocation(data, code, first, n + 1)
            error = abs(orders[-1] - benchmarks[str(code)]).max()
            assert error < 1.0e-8, (t, code, error)
            tests.append([t, code, len(states), error])
    return tests


def instructions(data):
    view, _, _, _, _, _, _, bars, liquidity = data[:9]
    p = view.panel
    step, minimum, notional = view.step, view.minimum, view.min_amount
    ticks = np.broadcast_to(p.ticks, p.close.shape)
    lot = np.stack((step, minimum, notional))
    out = []
    for j, stamp in enumerate(range(BEGIN, STOP, 3600)):
        i = (stamp - int(p.time[0])) // 3600
        assert p.time[i - 2] + 7200 == stamp and p.time[i - 1] + 3600 == stamp
        account = dict(volume=view.volume[i - 2], tick=ticks[i - 2], lot=lot)
        carry = p.funding[i] if i < len(p.time) else funding(stamp)[0]
        if stamp >= 1798383600:
            np.testing.assert_allclose(carry, funding(stamp)[0], rtol=0.0, atol=1.0e-7)
        quote = market(stamp, account, bars[j], p.close[i - 1], carry)
        risk = risk_at(stamp, p.close[i - 26 : i - 1])["8"]
        cap = {}
        for delay in PLAN["延迟"]:
            clock = np.arange(stamp - 169 * 3600, stamp - 3600, 60)
            qty = liquidity[j : j + 168].reshape(-1, 20, 2)
            cap[delay] = estimate_capacity(clock, qty, stamp, step, exit_rule(delay, 0.01))
            if stamp >= 1798398000:
                parent = read(ROOT / "plans" / f"{stamp}.json")
                np.testing.assert_allclose(
                    cap[delay], parent["capacities"][str(delay)], rtol=1.0e-10, atol=1.0e-8
                )
                assert parent["safety"]["8"] == risk
        out.append((stamp, account, quote, risk, cap, bars[j]))
    return out


def execute(packet, book, ceiling, plan):
    t, row, frame, risk, capacity, tape = packet
    params = scheme(plan["code"])
    lag = plan["lag"]
    own = book.held
    cash = book.cash
    step, minimum, notional = row["lot"]
    budget = 0.98 * min(cash, ceiling)
    gross = abs(own * frame[:, 6]).sum()
    enabled = plan["due"]
    goal = np.empty(20)
    assigned(
        frame,
        own,
        budget,
        plan["weights"],
        step,
        minimum,
        notional,
        plan["threshold"],
        goal,
        enabled or gross > cash,
        enabled,
        gross,
    )
    limits = RiskSignal(np.asarray(risk["flag"]), np.asarray(risk["drop"]), np.asarray(risk["gap"]))
    outcome = guarded_amounts(
        t,
        CONFIG["月末"],
        own,
        goal,
        book.restricted,
        step,
        minimum,
        capacity[lag],
        frame[:, 0],
        budget,
        limits,
        delivery_policy(lag, 0.01),
        params.risk,
    )
    action = outcome.goal
    cut = tape[lag // 60 : lag // 60 + 15]
    filled, price, _, grid, _ = match_volume(
        own,
        action,
        step,
        minimum,
        notional,
        budget,
        0.25,
        0.01,
        cut[:, :, 0].T,
        cut[:, :, 4:6].transpose(1, 0, 2),
        cut[:, :, 6:8].transpose(1, 0, 2),
    )
    small = abs(filled - own) <= step * 1.0e-7
    filled[small] = own[small]
    delta = filled - own
    spend = np.zeros(20)
    expected = np.zeros(20)
    timing = np.zeros(20)
    impact = np.zeros(20)
    commission = np.zeros(20)
    op, cl, rate, vol, tick, _, last = frame.T
    for j in range(20):
        expected[j] = allowance(abs(filled[j]) * cl[j], cl[j], vol[j], tick[j], 2.0, 7.5, 4.0)
        if small[j]:
            continue
        rows = np.nonzero(grid[j])[0]
        side = int(delta[j] > 0.0)
        units = step[j] * grid[j, rows]
        total = cut[rows, j, 4 + side]
        assert np.all(abs(units) <= total * 0.01 + step[j] * 1.0e-7)
        value = np.sum(units * cut[rows, j, 6 + side] / total)
        timing[j] = value - delta[j] * op[j]
        impact[j] = abs(value) * 0.0002 * (1.0 + np.sqrt(abs(delta[j]) * op[j] / max(1.0, 0.001 * vol[j])))
        commission[j] = abs(value + impact[j]) * 0.00075
        spend[j] = charge(delta[j], op[j], price[j], vol[j], 2.0, 7.5)
    np.testing.assert_allclose(spend, timing + impact + commission, atol=1.0e-6, rtol=0.0)
    movement = own * (op - last) + filled * (cl - op)
    observed = book.reserve - expected
    carry = own * rate
    gain = movement - spend + observed - carry
    amount = cash + gain.sum()
    after = Sleeve(amount, filled, expected, outcome.delivery.restricted)
    missing = abs(action - filled) > step * 1.0e-7
    record = np.column_stack(
        (
            movement,
            -timing,
            -impact,
            -commission,
            -carry,
            observed,
            gain,
            own,
            goal,
            action,
            filled,
            delta,
            price,
            abs(delta * op),
            filled * cl,
            missing,
            outcome.limited,
        )
    )
    if ceiling == 10000:
        base, review = settle_hour(t, book, plan, frame, row, capacity[lag], risk, tape)
        np.testing.assert_allclose(gain, review[:, 15], atol=1.0e-7, rtol=0.0)
        np.testing.assert_allclose(record[:, 10:13], review[:, 4:7], atol=1.0e-6, rtol=0.0)
        np.testing.assert_array_equal(base.restricted, after.restricted)
    return after, record


def run(state):
    begin = time.time()
    dataset = collect(state)
    lead = time.time()
    testing = check_locked(dataset)
    packets = instructions(dataset)
    n = len(packets)
    accounts = []
    candles = []
    coins = []
    cuts = []
    schedules = []
    for first in PLAN["起点偏移"]:
        for code in PLAN["名单"]:
            params = scheme(code)
            allocation_all, blocked, forced = allocation(dataset, code, first, n)
            for count in (1, 6, 14, n - first):
                short, _, _ = allocation(dataset, code, first, first + count)
                np.testing.assert_allclose(short, allocation_all[:count], atol=1.0e-9, rtol=0.0)
            for i, item in enumerate(allocation_all):
                schedules.append(
                    [
                        first,
                        code,
                        BEGIN + (first + i) * 3600,
                        int(blocked[i].sum()),
                        int(forced[i].sum()),
                        *item,
                    ]
                )
            for phase in range(params.interval):
                for ceiling in PLAN["金额"]:
                    for delay in PLAN["延迟"]:
                        book = initial()
                        label = [first, code, phase, ceiling, delay]
                        portfolio = []
                        path = [book.cash]
                        for j, packet in enumerate(packets[first:]):
                            t = packet[0]
                            plan = dict(
                                code=code,
                                due=j % params.interval == phase,
                                lag=delay,
                                weights=allocation_all[j],
                                threshold=params.entry.turnover_threshold,
                                safety=8,
                                reinvest=0,
                            )
                            current, logs = execute(packet, book, ceiling, plan)
                            totals = logs[:, :7].sum(0)
                            assert abs(current.cash - book.cash - totals[6]) < 1.0e-6
                            for symbol, row in zip(NAMES, logs, strict=True):
                                coins.append([*label, t, symbol, *row])
                            market = logs[:, 14]
                            candles.append(
                                [
                                    *label,
                                    t,
                                    book.cash,
                                    current.cash,
                                    *totals,
                                    logs[:, 13].sum(),
                                    abs(market).sum(),
                                    market.sum(),
                                    np.count_nonzero(logs[:, 11]),
                                    int(logs[:, 15].sum()),
                                    int(logs[:, 16].sum()),
                                ]
                            )
                            portfolio.append(logs)
                            book = current
                            path.append(book.cash)
                        active = len(path) - 1
                        assert active == n - first
                        times = np.array(path)
                        summed = np.stack(portfolio).sum(0)
                        gain = times[-1] - 10000.0
                        assert abs(gain - summed[:, 6].sum()) < 1.0e-6
                        for start in range(0, active, 6):
                            end = min(active, start + 6)
                            cuts.append(
                                [
                                    *label,
                                    BEGIN + (first + start) * 3600,
                                    end - start,
                                    times[start],
                                    times[end],
                                    times[end] - times[start],
                                ]
                            )
                        top = summed[:, 6].argmax()
                        low = summed[:, 6].argmin()
                        accounts.append(
                            [
                                *label,
                                active,
                                book.cash,
                                gain,
                                gain / active,
                                100.0 * np.max(1.0 - times / np.maximum.accumulate(times)),
                                100.0 * np.min(np.diff(times) / times[:-1]),
                                *summed[:, :6].sum(0),
                                summed[:, 13].sum(),
                                summed[:, 15].sum(),
                                NAMES[top],
                                summed[top, 6],
                                NAMES[low],
                                summed[low, 6],
                                (gain - summed[top, 6]) / active,
                            ]
                        )
    DEST.mkdir(parents=True, exist_ok=True)
    header = "偏移 策略 相位 上限 延迟 "
    signed = "行情 执行时点 滑点 手续费 资金费 退出准备变化 "
    results = (
        header
        + "小时 期末 净额 每小时 回撤 最差小时 "
        + signed
        + "换手 未完成 最佳合约 最佳净额 最差合约 最差净额 去最佳每小时"
    )
    individual = (
        header
        + "时间 合约 "
        + signed
        + "净额 原数量 原计划 限制目标 期末数量 成交数量 参考价格 换手 期末名义 未完成 防护"
    )
    records = header + "时间 期初 期末 " + signed + "净额 换手 总名义 净名义 成交合约 未完成 防护"
    verified = {}
    for title, head, body in [
        ("profiles", results, accounts),
        ("hours", records, candles),
        ("coins", individual, coins),
        ("blocks", header + "起点 经过小时 期初 期末 净额", cuts),
        ("decisions", "偏移 策略 时间 拦截 退出 " + " ".join(NAMES), schedules),
        ("cuts", "截止 行数 方向差 目标差", dataset[10]),
        ("old", "时刻 方向差 提议差", dataset[11]),
        ("latest", "决策 代码 阶段 最大差", testing),
        ("changes", "合约 时间 采集时间 最大差", dataset[9]),
    ]:
        file = DEST / (title + ".csv")
        assert all(len(v) == len(head.split()) for v in body), title
        write_csv(file, head.split(), body)
        verified[file.name] = digest(file)
    data = DEST / "replay.npz"
    view, steps, observed, late, spot, arrived, decision, bars, liq = dataset[:9]
    np.savez_compressed(
        data,
        steps=steps,
        interest=observed,
        known=late,
        cash=spot,
        cashTime=arrived,
        prices=bars,
        available=liq,
        frame=np.stack([k[2] for k in packets]),
        lot=packets[0][1]["lot"],
    )
    stamp = ROOT / "tape" / str(STOP) / "receipt.json"
    sources = {
        name: digest(Path(__file__).with_name(name))
        for name in ("pressure_recent_replay.py", "pressure_recent_sources.py")
    }
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            programs=sources,
            final=digest(stamp),
            observations=digest(data),
            files=verified,
            overlap=dataset[12],
            corrections=dataset[13],
            slowInputs=lead - begin,
            totalSeconds=time.time() - begin,
        ),
    )
    print("近期历史复算", len(accounts), len(candles), len(coins), len(cuts), time.time() - begin)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
