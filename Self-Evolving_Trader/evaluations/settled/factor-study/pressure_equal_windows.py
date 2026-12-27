from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from dataclasses import replace, fields
from pathlib import Path
import sys
import time
import numpy as np
from numba import njit
from sim.entry_filter import FlowHistory, select_month
from sim.position_overlay import PositionInputs
from sim.holding_filter import InterestHistory
from sim.portfolio_rotation import selected_targets, combine_targets
from sim.rotation_strategy import profile, turnover, allocated_shorts, MinuteInterest, aligned_interest
from sim.volume_allocation import match_volume
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from pressure_taper_engine import early_exit, guard_inventory
from pressure_engine import reduce20, assigned, charge, allowance
from pressure_prepared import view_at, STORAGE
from pressure_net_orders import WEIGHTS
from pressure_replicate_rotation import calibrated, SOURCES, BOOK, recover
from pressure_deadline_select import playback
from pressure_recent_asset import change
from pressure_audit import HOME

DEST = HOME / "equal-windows-100"
PLAN = DEST.with_suffix(".json")
KEY = "e054d087c7970368f741b85be3c16b78b6fbdd3a9f0a5869e114511a9547b65f"
RULE = read(PLAN)["design"]
N = RULE["小时"]


@njit(cache=True)
def replay(hour, minute, lot, depth, risk, weights, lag, remaining):
    size = len(hour)
    assert size == len(weights) and remaining - size >= 3
    cash = 10000.0
    old = np.zeros(20)
    blocked = np.zeros(20, np.bool_)
    reserve = np.zeros(20)
    step, minimum, notional = lot[0], lot[1], lot[2]
    flows = np.zeros((size, 20))
    orders = np.zeros((size, 20))
    trace = np.zeros((size, 3))
    positions = np.zeros(20)
    changes = np.zeros(3)
    for h in range(size):
        frame = hour[h]
        gross = reduce20(np.abs(old * frame[:, 6]))
        budget = 0.98 * min(10000.0, cash)
        assigned(frame, old, budget, weights[h], step, minimum, notional, 0.01, positions, True, True, gross)
        early_exit(old, positions, remaining - h, 8, 3, 1, 6, depth[h], step, minimum, blocked)
        guard_inventory(old, positions, risk[h], frame[:, 0], step, minimum, budget, 2, 0.05, changes)
        part = minute[h, :, lag : lag + 15]
        prior = np.where(frame[:, 5] > 0.0, old, 0.0)
        held, price, _, _, _ = match_volume(
            prior,
            positions,
            step,
            minimum,
            notional,
            budget,
            0.25,
            0.01,
            part[:, :, 0],
            part[:, :, 1:3],
            part[:, :, 3:5],
        )
        for j in range(20):
            op, close, carry, vol, tick, active, last = frame[j]
            signed = held[j] - old[j]
            trade = abs(signed * op)
            expense = 0.0
            if trade > 1.0e-7:
                if active > 0.0:
                    expense = charge(signed, op, price[j], vol, 2.0, 7.5)
                else:
                    expense = allowance(trade, op, vol, tick, 2.0, 7.5, 4.0) + 0.002 * trade
            expected = allowance(abs(held[j]) * close, close, vol, tick, 2.0, 7.5, 4.0)
            gain = (
                old[j] * (op - last)
                + held[j] * (close - op)
                - expense
                - old[j] * carry
                + reserve[j]
                - expected
            )
            flows[h, j] = gain
            orders[h, j] = held[j]
            trace[h, 0] += trade
            trace[h, 1] += abs(held[j]) * close
            trace[h, 2] += abs(positions[j] - held[j]) > step[j] * 1.0e-7
            reserve[j] = expected
        cash += reduce20(flows[h])
        assert cash > 0.0
        old = held
    return flows, orders, trace


def basis(key):
    y, o, m = key
    times, names, volume, live, observed, decisions = BOOK[key]
    raw, prices, enabled, total, bought, spot, spot_buy = SOURCES[key]
    np.testing.assert_array_equal(enabled, live)
    np.testing.assert_array_equal(total, volume)
    terms = observed[958:-2]
    inputs = PositionInputs(
        decisions, raw, times[:-2], prices[:-2], live[:-2], terms[:, :, 3], terms[:, :, 2], terms[:, :, 4]
    )
    flow = FlowHistory(times[790:-2], total[790:-2], bought[790:-2], spot, spot_buy)
    spec = profile(52)
    base = select_month(inputs, flow, spec.entry)
    context = InterestHistory(times[934:-2], observed[934:-2, :, 0])
    verified, _ = recover(key, times, names, observed)
    quantities = np.exp(verified[958:-2, :, :, 0].transpose(0, 2, 1)).reshape(-1, 20)
    ticks = np.arange(int(decisions[0]) - 7200, int(decisions[-1]) - 3600, 300)
    logged = aligned_interest(decisions, MinuteInterest(ticks, quantities), spec.sample_count)
    np.testing.assert_allclose(logged, terms[:, :, 0], rtol=0.0, atol=1.0e-5, equal_nan=True)
    score, valid = turnover(logged, flow, live[958:-2], spec)
    return base, context, decisions, score, valid, spec


def window(data, a, b):
    source, observed, clock, score, valid, spec = data
    view = replace(source, **{f.name: getattr(source, f.name)[a:b] for f in fields(source)})
    holding = InterestHistory(observed.time[a : b + 24], observed.log_quantity[a : b + 24])
    decisions = selected_targets(clock[a:b], view, holding, spec.holding)
    active = allocated_shorts(decisions.expansion, score[a:b], valid[a:b], spec.turnover)
    result = combine_targets(active, 6, 1)
    assert np.max(abs(result).sum(1)) <= 1.0 + 1.0e-8
    assert abs(result[0]).sum() <= 1.0 / 6.0 + 1.0e-8
    return result


def by_month(key):
    year, alt, m = key
    data = basis(key)
    k = year, alt
    source = view_at(k, 0.0068 if year == 2022 else 0.0)
    a, b = source.spans[m]
    same = window(data, 0, b - a)
    benchmark = WEIGHTS[year, alt, 56][52][a:b]
    reference = float(abs(same - benchmark).max())
    assert reference < 1.0e-8, (key, reference)
    lot = source.lot[m]
    limit = b - a - (168 if year == 2026 and m == 11 else 0)
    rows = []
    coins = []
    tests = []
    for offset in range(0, limit - N + 1, RULE["步长"]):
        idx = a + offset
        cut = slice(idx, idx + N)
        targets = window(data, offset, offset + N)
        assert (
            source.clock[idx] % 86400 == 0 and source.clock[idx + N - 1] - source.clock[idx] == (N - 1) * 3600
        )
        assert utc(source.clock[idx])[:7] == utc(source.clock[idx + N - 1])[:7]
        rem = b - idx + (168 if year == 2026 and m == 11 else 0)
        names = source.symbols[idx]
        assert np.array_equal(names, source.symbols[idx + N - 1])
        for lag in RULE["延迟"]:
            position = STORAGE[k][3][lag, 0.01][cut]
            risk = STORAGE[k][4][8][cut]

            def simulate(w):
                return replay(source.hour[cut], source.minute[cut], lot, position, risk, w, lag // 60, rem)

            raw, hold, log = simulate(targets)
            pnl = raw.sum()
            args = [year, alt, m + 1, int(source.clock[idx]), lag]
            if not offset:
                _, full = playback((56, 52, 0, lag, 0, year, alt), m, 10000.0, 0.01, 0, 23, True)
                assert full[0] == 0
                gap = float(abs(full[3][:N] - raw.sum(1)).max())
                holding = float(abs(full[-1][:N, :, 1] - hold).max())
                tests.append([*args, reference, gap, holding])
                assert gap < 1.0e-6 and holding < 1.0e-5
            values = raw.sum(0)
            best = values.argmax()
            rows.append(
                [
                    *args,
                    pnl,
                    pnl / N,
                    names[best],
                    values[best],
                    pnl - values[best],
                    log[:, 0].sum(),
                    log[:, 1].mean(),
                    int(log[:, 2].sum()),
                ]
            )
            for j, symbol in enumerate(names):
                line = [*args, symbol, values[j], int(np.any(targets[:, j]))]
                for method in (1, 2):
                    if not np.any(targets[:, j]):
                        assert abs(values[j]) < 1.0e-8
                        line.extend([pnl, 0.0, 0])
                        continue
                    revised, _ = change(targets, j, method)
                    net, q, _ = simulate(revised)
                    assert np.all(q[:, j] == 0.0)
                    adjusted = net.sum()
                    diff = abs(q - hold) > lot[0] * 1.0e-7
                    diff[:, j] = False
                    line.extend([adjusted, adjusted - pnl + values[j], int(diff.sum())])
                coins.append(line)
    return rows, coins, tests


def main(n):
    start = time.time()
    assert (
        1 <= n <= 28
        and digest(PLAN) == KEY
        and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    )
    assert digest(DEST / "draft.json") == RULE["初稿"]
    calibrated()
    jobs = sorted(SOURCES)
    assert len(jobs) == 72
    results = {jobs[0]: by_month(jobs[0])}
    print("同期限回放", jobs[0], len(results[jobs[0]][0]), time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(by_month, k): k for k in jobs[1:]}
        for f in as_completed(pending):
            results[pending[f]] = f.result()
            if len(results) % 12 == 0:
                print(len(results), time.time() - start, flush=True)
    accounts, assets, checks = ([q for job in jobs for q in results[job][i]] for i in range(3))
    assert len(checks) == 144 and len(assets) == len(accounts) * 20
    header = "年 递补 月 起始 延迟 "
    files = {}
    for name, columns, rows in [
        ("windows", header + "净收益 每小时 最佳合约 原贡献 去掉贡献 成交额 平均持仓 未完成", accounts),
        (
            "assets",
            header + "合约 原贡献 有目标 保留现金 其它变化 其它仓位 同向分配 同向其它变化 同向其它仓位",
            assets,
        ),
        ("checks", header + "权重差 净额差 仓位差", checks),
    ]:
        path = DEST / (name + ".csv")
        assert all(len(row) == len(columns.split()) for row in rows), name
        write_csv(path, columns.split(), rows)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, source=digest(Path(__file__)), files=files, elapsed=time.time() - start),
    )
    print("窗口及分合约记录", len(accounts), len(assets), len(checks), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
