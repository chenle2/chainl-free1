from __future__ import annotations
import sys
import time
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from sim.volume_allocation import match_volume
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import timestamp, utc
from pressure_audit import HOME, tab
from pressure_earlier_history import (
    prepare,
    TARGET,
    FEEDS,
    SCHEDULE,
    BANK,
    TRIAL,
    run_year,
    prices,
    START,
    SYMBOL,
)
from pressure_marks import reconstruct

KEY = "7682ad3fc0a714d1dfff4a9ce3603ee43978eecfdf62554f6ac7975b3bcded0c"
PLAN = HOME / "tail-48.json"
FOLDER = HOME / "tail-48"
POINT = timestamp("2022-05-11T13:00:00Z")
LOC = (POINT - START) // 3600
MARKS = {}
ARCHIVE = {}


def check():
    assert digest(PLAN) == KEY and all(digest(Path(name)) == h for name, h in read(PLAN)["inputs"].items())
    prepare()
    data = FEEDS[min(FEEDS)]
    values = np.full((8760, 60, 20, 3), np.nan)
    for a, b in data.spans:
        book = prices(utc(int(data.clock[a]))[:7])
        for j, asset in enumerate(data.symbols[a]):
            actual = book.markets[asset]
            n = int(data.hour[a:b, j, 5].sum())
            hist = actual.bars[: n * 60, 1:4].reshape(n, 60, 3)
            np.testing.assert_allclose(hist[:, -1, 2], data.hour[a : a + n, j, 1], rtol=1.0e-7, atol=1.0e-8)
            values[a : a + n, :, j] = hist
    MARKS["bars"] = values
    MARKS["close"] = np.ascontiguousarray(values[:, :, :, 2])
    index = tab(TARGET / "books.csv")
    assert digest(TARGET / "books.csv") == read(TARGET / "proof.json")["receipts"]["books.csv"]
    for r in index[index.关持仓 == 0].itertuples():
        ARCHIVE[r.版本, r.起点, r.延迟, r.复投] = r.文件, r.摘要


def provision(held, price, liquidity, tick):
    gross = abs(held) * price
    return gross * (
        (7.5 + 2.0 * (1.0 + np.sqrt(gross / np.maximum(1.0, liquidity * 0.001)))) / 10000.0
        + 0.5 * np.maximum(tick / price, 0.0004)
    )


def hourly(k, data, full, capital, lag, wealth, sym, minute_nav):
    tape = data.hour[k]
    origin = full[k - 1, :, 1]
    actual = full[k, :, 1]
    requested = full[k, :, 0]
    op, final, _, liquidity, tick, active, prior = tape.T
    assert np.all(active == 1.0)
    budget = 0.98 * (capital if wealth else min(capital, 10000.0))
    first = lag // 60
    market = data.minute[k, :, first : first + 15]
    step, least, minimum = data.lot[4]
    quantity, average, _, fills, _ = match_volume(
        origin,
        requested,
        step,
        least,
        minimum,
        budget,
        0.25,
        0.01,
        market[:, :, 0],
        market[:, :, 1:3],
        market[:, :, 3:5],
    )
    assert np.max(abs(quantity - actual) / step) < 1.0e-5
    moved = actual - origin
    executed = np.zeros((60, 20))
    executed[first : first + 15] = fills.T * step
    signed = origin + executed.cumsum(axis=0)
    old = signed - executed
    amount = np.zeros((60, 20))
    units = np.zeros((60, 20))
    slips = np.zeros_like(amount)
    fees = np.zeros_like(amount)
    delays = np.zeros_like(amount)
    for minute, j in zip(*np.nonzero(executed)):
        order = executed[minute, j]
        slot = minute - first
        direction = int(order > 0.0)
        possible = market[j, slot, 1 + direction]
        assert abs(order) <= 0.01 * possible + step[j] * 1.0e-6
        price = market[j, slot, 3 + direction] / possible
        coefficient = 0.0002 * (1.0 + np.sqrt(abs(moved[j]) * op[j] / max(1.0, liquidity[j] * 0.001)))
        fill = price * (1.0 + np.sign(order) * coefficient)
        signed_amount = order * fill
        units[minute, j] = price
        fees[minute, j] = abs(signed_amount) * 0.00075
        slips[minute, j] = order * (fill - price)
        delays[minute, j] = order * (price - op[j])
        amount[minute, j] = signed_amount + fees[minute, j]
    np.testing.assert_allclose((delays + slips + fees).sum(0), full[k, :, 2], atol=1.0e-6, rtol=0.0)
    before = full[k - 1, :, 4] - full[k, :, 3] - origin * prior
    pocket = before - amount.cumsum(axis=0)
    high, low, close = np.moveaxis(MARKS["bars"][k], 2, 0)
    assert np.isfinite(close).all()
    pos = pocket + signed * close - provision(signed, close, liquidity, tick)
    nav = capital + pos.sum(axis=1)
    np.testing.assert_allclose(nav, minute_nav[k * 60 : k * 60 + 60], atol=1.0e-5, rtol=0.0)
    np.testing.assert_allclose(pos[-1], full[k, :, 5], atol=1.0e-5, rtol=0.0)
    stress_old = np.where(old < 0, high, low)
    stress_new = np.where(signed < 0, high, low)
    lower_before = pocket + amount + old * stress_old - provision(old, stress_old, liquidity, tick)
    lower_after = pocket + signed * stress_new - provision(signed, stress_new, liquidity, tick)
    lower = capital + np.minimum(lower_before, lower_after).sum(1)
    assert np.all(lower <= nav + 1.0e-5)
    first_mark = origin * (final - prior)
    increment = moved * (final - op)
    provision_diff = full[k - 1, :, 4] - full[k, :, 4]
    np.testing.assert_allclose(
        first_mark + increment - full[k, :, 2] - full[k, :, 3] + provision_diff,
        pos[-1],
        atol=1.0e-5,
        rtol=0.0,
    )
    freeze = first_mark - full[k, :, 3] + full[k - 1, :, 4] - provision(origin, final, liquidity, tick)
    c = sym
    hour = [
        int(data.clock[k]),
        capital,
        nav[-1],
        nav.min(),
        lower.min(),
        op[c],
        final[c],
        origin[c],
        requested[c],
        actual[c],
        first_mark[c],
        increment[c],
        -delays[:, c].sum(),
        -slips[:, c].sum(),
        -fees[:, c].sum(),
        -full[k, c, 3],
        provision_diff[c],
        pos[-1, c],
        freeze[c],
        pos[-1, c] - freeze[c],
        pos[-1].sum() - pos[-1, c],
        (np.abs(signed[:, c]) * close[:, c] / nav).max(),
    ]
    timeline = np.column_stack(
        [
            np.arange(60) * 60 + data.clock[k],
            nav,
            lower,
            close[:, c],
            high[:, c],
            low[:, c],
            signed[:, c],
            executed[:, c],
            units[:, c],
            pos[:, c],
            np.sum(np.abs(signed) * close, axis=1),
        ]
    )
    return hour, timeline


def case(job):
    code, p, delay, wealth = job
    path, ref = ARCHIVE[job]
    assert digest(TARGET / path) == ref
    src = FEEDS[min(FEEDS)]
    pos = list(src.symbols[LOC]).index(SYMBOL)
    step, threshold = SCHEDULE[code]
    settings = [10000.0, 10000.0, wealth, 7.5, 2.0, 4.0, 0.01, threshold]
    params = TRIAL[0, code]
    _, net, _, details = run_year(
        src, params, np.arange(8760) % step == p, delay, settings, True, 1, 2, BANK[delay, 0.01]
    )
    with np.load(TARGET / path, allow_pickle=False) as z:
        np.testing.assert_allclose(net, z["hourly"][:, 1], atol=1.0e-6, rtol=0.0)
    base = 10000.0 + np.r_[0.0, net.cumsum()]
    nav, gross, large, checks = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        details,
        MARKS["close"],
        delay // 60,
        0.01,
        wealth,
        10000.0,
        10000.0,
    )
    np.testing.assert_allclose(nav[59::60], base[1:], atol=1.0e-5, rtol=0.0)
    assert np.isfinite(nav).all()
    slices = []
    records = []
    for t in range(LOC - 16, LOC + 20):
        breakdown, minute = hourly(t, src, details, base[t], delay, wealth, pos, nav)
        slices.append([*job, int((t % step) == p), params[t, pos], *breakdown])
        records.append(minute)
    tape = np.vstack(records)
    start = np.r_[10000.0, nav]
    low = np.nanmin(tape[:, 2])
    drops = start[60:] / start[:-60] - 1.0
    worst = np.argmin(drops)
    cash = nav > 0.0
    metrics = [
        *job,
        nav.min(),
        low,
        100.0 * (1.0 - start / np.maximum.accumulate(start)).max(),
        100.0 * drops[worst],
        int(START + 60 * worst),
        100.0 * np.min(start[1:] / start[:-1] - 1.0),
        int((~cash).sum()),
        np.max(gross[cash] / nav[cash]),
        np.max(large[cash] / nav[cash]),
        max(checks[2:]),
    ]
    return slices, tape, metrics


def main(n):
    begin = time.time()
    check()
    jobs = sorted(ARCHIVE)
    assert len(jobs) == 136
    chosen = (36, 1, 180, 1)
    out = {chosen: case(chosen)}
    print("重算", out[chosen][-1], flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(case, q): q for q in jobs if q != chosen}
        for f in as_completed(active):
            out[active[f]] = f.result()
    FOLDER.mkdir(exist_ok=True, parents=True)
    tables = {}
    prefix = "方案 相位 延迟 复投 "
    main_file = FOLDER / "tape.npz"
    np.savez_compressed(main_file, jobs=np.asarray(jobs), data=np.stack([out[q][1] for q in jobs]))
    tables[main_file.name] = digest(main_file)
    cols = "时刻 可平仓净值 不利估值 收盘 最高 最低 持仓 改变 成交均价 合约净额 组合名义金额".split()
    for name, columns, rows in [
        (
            "profiles",
            prefix
            + "最低分钟净值 窗口不利下界 分钟最大回撤 最差一小时 起点 最差一分钟 非正分钟数 组合最高占比 个币最高占比 复算最大差",
            [out[q][2] for q in jobs],
        ),
        (
            "hours",
            prefix
            + "计划调仓 信号权重 时刻 期初 期末 小时内最低 不利下界 开盘 收盘 原持仓 目标持仓 成交后持仓 原仓行情 调仓行情 延迟 滑点 手续费 资金费 准备金变化 合约损益 原仓不变 调整差异 其他合约 最高占比",
            [r for q in jobs for r in out[q][0]],
        ),
        ("selected", " ".join(cols), out[chosen][1].tolist()),
    ]:
        f = FOLDER / (name + ".csv")
        assert all(len(row) == len(columns.split()) for row in rows)
        write_csv(f, columns.split(), rows)
        tables[f.name] = digest(f)
    frozen(
        FOLDER / "proof.json",
        dict(
            program=digest(Path(__file__)),
            plan=KEY,
            tables=tables,
            sample=list(chosen),
            columns=cols,
            elapsed=time.time() - begin,
        ),
    )
    print(
        "所有账户",
        len(jobs),
        "净值最小",
        min(out[q][2][4] for q in jobs),
        min(out[q][2][5] for q in jobs),
        time.time() - begin,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
