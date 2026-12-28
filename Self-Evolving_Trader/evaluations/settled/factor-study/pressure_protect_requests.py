from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_recovery_orders import normalize, select, DEST as SOURCE
from pressure_shock_orders import engine, STORAGE, PRICES_FLAT, FEED, SIGNAL, WEIGHTS
from pressure_shock_execution import adjust_at, local_order, early_exit, guard_inventory
from pressure_engine import assigned, reduce20, charge
from pressure_audit import HOME, tab

DEST = HOME / "protection-orders-103"
PLAN = DEST.with_suffix(".json")
KEY = "6e60deedefcc7ab71956bab08f72f68314bc505e1ad668136d4fb936c3c0f744"
DESIGN = read(PLAN)["design"]


def observe(row):
    key = row.年, row.递补
    m = row.月 - 1
    delay = row.延迟
    lag = delay // 60
    wait = row.等待
    ceiling = row.上限
    begin, end = STORAGE[key][0].spans[m]
    distribution = WEIGHTS[row.年, row.递补, 56][52][begin:end]
    prices = PRICES_FLAT[key][begin * 60 : end * 60]
    triggers = SIGNAL[key][begin * 60 : end * 60]
    flow = FEED[key][begin:end]
    responses = np.zeros(len(triggers))
    trace = np.zeros_like(responses)
    src, result = engine(key, m, row.期初, ceiling, delay, 2, wait, responses)
    code, _, _, pnl, nav, costs, ledger, journal = result
    assert not code and abs(nav[-1] - row.期末) < 1.0e-6
    np.testing.assert_allclose(
        [pnl.sum(), *costs.sum(0), *journal.sum(0)],
        [
            row.净额,
            row.成交额,
            row.执行支出,
            row.资金费,
            row.成交分钟合约数,
            row.变更次数,
            row.计划减仓,
            row.减仓名义,
            row.对照目标,
            row.禁止增加,
            row.减仓分钟,
            row.保护小时,
            row.临时成交,
            row.保护下买回,
        ],
        atol=1.0e-5,
        rtol=0.0,
    )
    label = [row.确认, ceiling, delay, wait, row.年, row.月]
    cash = row.期初
    locked = np.zeros(20, dtype=np.bool_)
    step, minimum, notional = src.lot[m]
    cap = np.full(20, np.inf)
    stage = np.full(20, -1, dtype=np.int64)
    expires = np.zeros(20, dtype=np.int64)
    crossed = np.full(20, -1, dtype=np.int64)
    flips = np.zeros(3)
    record = []
    checks = []
    desired = np.empty(20)
    for t in range(len(pnl)):
        frame = src.hour[t]
        old = ledger[t - 1, :, 1] if t else np.zeros(20)
        gross = reduce20(abs(old * frame[:, 6]))
        limit = 0.98 * min(ceiling, cash)
        assigned(
            frame, old, limit, distribution[t], step, minimum, notional, 0.01, desired, True, True, gross
        )
        depth = STORAGE[key][3][delay, 0.01][begin + t]
        warning = STORAGE[key][4][8][begin + t]
        early_exit(old, desired, len(pnl) - t, 8, 3, 1, 6, depth, step, minimum, locked)
        guard_inventory(old, desired, warning, frame[:, 0], step, minimum, limit, 2, 0.05, flips)
        cash += pnl[t]
        if not journal[t, 6]:
            continue
        counters = np.zeros(9)
        counters[6] = 1.0
        prior = np.where(frame[:, 5] > 0.0, old, 0.0)
        current = prior.copy()
        aim = desired.copy()
        window = (notional, src.minute[t, :, :, 0], src.minute[t, :, :, 1:3], src.minute[t, :, :, 3:5])
        stop = 18 if t + 1 == len(pnl) else 60
        grid = np.zeros((60, 20))
        pending = []
        filled_count = 0
        for k in range(stop):
            now = 60 * t + k
            signal = now - wait - 1
            if signal < 0:
                signal = -1
            base = stage.copy()
            retired = now >= expires
            mark = prices[max(0, now - 1)]
            affected = adjust_at(
                now,
                signal,
                triggers,
                2,
                0,
                current,
                mark,
                step,
                minimum,
                expires,
                stage,
                cap,
                trace,
                60,
                counters,
            )
            fresh = (stage >= 0) & ((stage > base) | retired)
            if np.any(fresh):
                assert signal >= 0
            crossed[fresh] = signal + 1
            normal = lag <= k < min(stop, lag + 15)
            if not affected and not normal:
                continue
            demand = aim < -cap
            counters[4] += np.count_nonzero(demand & (aim < np.minimum(0.0, current) - step * 1.0e-7))
            aim[demand] = -cap[demand]
            wanted = aim if normal else np.maximum(current, -cap)
            orders = np.minimum(np.maximum(-current, 0.0), np.maximum(wanted - current, 0.0))
            before = current.copy()
            current, changes = local_order(
                before, aim, cap, step, minimum, limit, window, flow[t, k], k, normal, counters
            )
            if not normal:
                counters[7] += np.count_nonzero(changes)
            rests = (stage >= 0) & (before < 0.0) & (changes > 0)
            filled_count += np.count_nonzero(rests)
            counters[8] += np.count_nonzero(rests)
            grid[k] = changes * step
            assert np.all(grid[k, rests] <= orders[rests] + step[rests] * 1.0e-6)
            for j in np.flatnonzero((stage >= 0) & (orders >= minimum - step * 1.0e-7)):
                assert crossed[j] >= 1 and now >= crossed[j] + wait
                portion = grid[k, j]
                assert portion >= 0.0
                quote = flow[t, k, j]
                price = quote[4] / quote[2] if quote[2] > 0.0 else 0.0
                regular = min(max(0.0, -before[j]), max(0.0, desired[j] - before[j])) if normal else 0.0
                event = int(src.clock[t]) + k * 60
                issued = int(src.clock[0]) + int(crossed[j]) * 60
                pending.append(
                    [
                        *label,
                        str(src.symbols[t, j]),
                        issued,
                        event,
                        int(stage[j]),
                        int(normal),
                        regular,
                        before[j],
                        orders[j],
                        portion,
                        step[j],
                        minimum[j],
                        mark[j],
                        quote[2],
                        price,
                        frame[j, 0],
                        frame[j, 3],
                    ]
                )
        np.testing.assert_allclose(counters, journal[t], atol=1.0e-6, rtol=0.0)
        np.testing.assert_allclose(current, ledger[t, :, 1], atol=1.0e-6, rtol=1.0e-10)
        np.testing.assert_allclose(
            trace[t * 60 : t * 60 + stop], responses[t * 60 : t * 60 + stop], atol=1.0e-6, rtol=0.0
        )
        err = 0.0
        for j in np.flatnonzero((abs(grid).sum(0) > 0.0) & (frame[:, 5] > 0.0)):
            total = 0.0
            for side in (0, 1):
                direction = grid[:, j] > 0.0 if side else grid[:, j] < 0.0
                unit = grid[direction, j].sum()
                if not unit:
                    continue
                chunk = flow[t, direction, j]
                average = (chunk[:, 3 + side] / chunk[:, 1 + side] * grid[direction, j]).sum() / unit
                total += charge(unit, frame[j, 0], average, frame[j, 3], 2.0, 7.5)
            err = max(err, abs(total - ledger[t, j, 2]))
        assert err < 1.0e-6
        assert sum(r[14] > 0.0 for r in pending) == filled_count
        checks.append(
            [*label, int(src.clock[t]), len(pending), filled_count, err, abs(journal[t, 2] - counters[2])]
        )
        record.extend(pending)
    assert abs(cash - row.期末) < 1.0e-6 and sum(x[8] for x in checks) == row.保护下买回
    return record, checks


def main():
    started = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == value for f, value in read(PLAN)["inputs"].items())
    normalize()
    source = tab(SOURCE / "months.csv")
    focus = source[
        (source.行动 == 2)
        & source.样本.isin(["原名单", "早期"])
        & (source.保护小时 > 0)
        & source.确认.isin(DESIGN["条件"])
    ]
    orders = []
    totals = []
    for group in DESIGN["条件"]:
        select(group)
        section = focus[focus.确认 == group]
        for record in section.itertuples():
            rows, verified = observe(record)
            orders.extend(rows)
            totals.extend(verified)
        print("条件核对", group, len(section), len(orders), len(totals), time.time() - started, flush=True)
    assert len(totals) == focus.保护小时.sum()
    prefix = "条件 上限 常规延迟 等待 年 月 "
    title = (
        prefix
        + "合约 信号时点 尝试时点 档位 常规时间 原买回 持仓 请求 成交 步长 最低数量 上一分钟标记 可见买量 分钟买价 开盘价 事前成交额"
    )
    tests = prefix + "整点 尝试 成交 成本差 目标额差"
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for token, columns, rows in [("requests", title, orders), ("verified", tests, totals)]:
        path = DEST / (token + ".csv")
        assert all(len(r) == len(columns.split()) for r in rows)
        write_csv(path, columns.split(), rows)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            files=files,
            base=digest(SOURCE / "proof.json"),
            seconds=time.time() - started,
        ),
    )
    print("核对小时成交", len(orders), len(totals), time.time() - started)


if __name__ == "__main__":
    main()
