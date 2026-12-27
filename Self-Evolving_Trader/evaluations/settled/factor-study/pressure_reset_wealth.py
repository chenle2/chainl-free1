from __future__ import annotations
import time
import sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.basket import utc
from pressure_audit import HOME, CASES, tab
from pressure_bounded_engine import simulate, FailedFill
from pressure_net_orders import setup, WEIGHTS, STUDY as SPEC, DEST as BASE
from pressure_prepared import STORAGE, view_at, RULES
from pressure_minute_prices import OUTPUT
from pressure_marks import reconstruct
from normalized_2022 import prices

PLAN = HOME / "attribution-66.json"
KEY = "e649310abe826e0ca6c8deb833c63e62906ed43b5ce1486e22bdfca4a4491de2"
STUDY = read(PLAN)["design"]
DEST = HOME / "attribution-66"
MARK = {}
EXPECTED = {}
SAMPLES = [(2022, 0), *CASES]


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    proof = read(BASE / "proof.json")
    assert (
        proof["script"] == digest(Path(__file__).with_name("pressure_net_orders.py"))
        and digest(BASE / "annual.csv") == proof["files"]["annual.csv"]
    )
    data = tab(BASE / "annual.csv")
    usable = data[
        (data.参与率 == 0.01)
        & data.措施.isin(STUDY["措施"])
        & data.方案.isin(STUDY["方案"])
        & (data.高成本 == 0)
        & ((data.年 != 2022) | (data.终止价 == 0.0068))
    ]
    for r in usable.itertuples():
        ident = r.方案, r.措施, r.相位, r.延迟, r.复投, r.年, r.递补
        EXPECTED[ident] = (r.期初, r.期末, r.成交数, r.交易成本, r.资金费, r.终止价)

    for y, o in SAMPLES:
        src = STORAGE[y, o][0]
        if y == 2022:
            rates = np.full((8760, 60, 20), np.nan)
            for a, b in src.spans:
                book = prices(utc(src.clock[a])[:7])
                for j, symbol in enumerate(src.symbols[a]):
                    count = int(src.hour[a:b, j, 5].sum())
                    rates[a : a + count, :, j] = book.markets[symbol].bars[: count * 60, 3].reshape(count, 60)
            MARK[y, o] = rates
        else:
            path = OUTPUT / f"{y}-{o}.npy"
            assert digest(path) == read(OUTPUT / "register.json")["files"][path.name]
            MARK[y, o] = np.ascontiguousarray(np.load(path, allow_pickle=False, mmap_mode="r")[:, :, :, 0])
    print("年度基准", len(EXPECTED), flush=True)


def reset_span(src, month):
    if month < 0:
        return src, 0, len(src.clock)
    start, stop = src.spans[month]
    boundaries = np.zeros((12, 2), np.int64)
    boundaries[month, 1] = stop - start
    boundaries[month + 1 :] = stop - start
    partial = {k: getattr(src, k)[start:stop] for k in ["hour", "minute", "symbols", "clock"]}
    return SimpleNamespace(**partial, lot=src.lot, exit=src.exit, spans=boundaries), start, stop


def calculate(job, month, capital):
    model, variant, phase, delay, reinvest, y, o = job
    key = y, o
    full = view_at(key, EXPECTED[job][-1])
    src, a, b = reset_span(full, month)
    stride, threshold = SPEC["选项"][variant][1:3]
    params = np.array([capital, 10000.0, reinvest, 7.5, 2.0, 4.0, 0.01, threshold])
    interests = WEIGHTS[y, o, model][variant][a:b]
    action = SPEC["预防"]
    shocks = STORAGE[key][4][action][a:b]
    capacity = STORAGE[key][3][delay, 0.01][a:b]
    offset = delay // 60
    on = np.arange(a, b) % stride == phase
    _, mode, _, _, maximum = RULES["规则"][action]
    result = simulate(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        interests,
        on,
        offset,
        params,
        True,
        1,
        2,
        capacity,
        shocks,
        mode,
        maximum,
        np.zeros(3),
    )
    fail, position, symbol, net, gross, by_asset, stats, tape = result
    if fail:
        raise FailedFill(f"{src.clock[position]} {symbol} 资金或成交不足")
    np.testing.assert_allclose(net, tape[:, :, 5].sum(1), atol=1.0e-6, rtol=0.0)
    nav, market, largest, proof = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        tape,
        MARK[key][a:b],
        offset,
        0.01,
        reinvest,
        capital,
        10000.0,
    )
    assert np.isfinite(nav).all() and np.min(nav) > 0.0
    np.testing.assert_allclose(nav[59::60], capital + np.cumsum(net), atol=1.0e-5, rtol=0.0)
    paid = tape[:, :, 2].copy()
    for u, v in src.spans:
        if v > u:
            paid[v - 1] += tape[v - 1, :, 4]
    financing = tape[:, :, 3]
    priced = tape[:, :, 5] + paid + financing
    np.testing.assert_allclose([paid.sum(), financing.sum()], [stats[1], stats[2]], rtol=0.0, atol=1.0e-6)
    revenue = capital + net.sum()
    path = np.r_[capital, nav]
    loss = 100.0 * np.max(1.0 - path / np.maximum.accumulate(path))
    single = 100.0 * np.min(path[1:] / path[:-1] - 1.0)
    elapsed = 100.0 * np.min(path[60:] / path[:-60] - 1.0)
    days = net.reshape(-1, 24).sum(1)
    daily = 100.0 * np.min(days / path[:-1:1440])
    brief = [
        capital,
        revenue,
        net.size,
        net.mean(),
        loss,
        daily,
        elapsed,
        single,
        gross.mean(),
        stats[0],
        stats[1],
        stats[2],
        stats[3],
        stats[4],
        stats[5],
        market.max(),
        max(proof[2:]),
        path.max(),
        path.min(),
    ]
    assets = []
    for m, (u, v) in enumerate(src.spans):
        if v <= u:
            continue
        for c, coin in enumerate(src.symbols[u]):
            value = by_asset[m, c]
            cost = paid[u:v, c].sum()
            funding = financing[u:v, c].sum()
            movement = priced[u:v, c].sum()
            assert abs(movement - cost - funding - value) < 1.0e-6
            assets.append([m + 1, coin, movement, cost, funding, value])
    return brief, assets, nav[:60], nav[-60:], net.reshape(-1, 24).sum(axis=1)


def perform(job):
    init, finish, trades, fees, funding, _ = EXPECTED[job]
    rows = []
    assets = []
    days = []
    boundaries = []
    failures = []
    profile = None
    for mode, index, capital in [("连续", -1, init), ("年度", -1, 10000.0)] + [
        ("月度", j, 10000.0) for j in range(12)
    ]:
        prefix = [*job, mode, index + 1]
        if mode == "年度" and init == 10000.0:
            out = profile
        else:
            try:
                out = calculate(job, index, capital)
            except FailedFill as exc:
                if mode == "连续":
                    raise
                failures.append([*prefix, str(exc)])
                continue
        brief, contracts, start, end, daily = out
        if mode == "连续":
            profile = out
            np.testing.assert_allclose(
                [brief[1], brief[12], brief[10], brief[11]],
                [finish, trades, fees, funding],
                rtol=0.0,
                atol=1.0e-5,
            )
        assert abs(sum(r[-1] for r in contracts) - (brief[1] - capital)) < 1.0e-5
        rows.append([*prefix, *brief])
        assets.extend([*prefix, *x] for x in contracts)
        days.extend([*prefix, j, float(x)] for j, x in enumerate(daily))
        boundaries.append(np.concatenate((start, end)))
    return rows, assets, days, boundaries, failures


def main(n):
    started = time.time()
    prepare()
    jobs = sorted(EXPECTED)
    results = {jobs[0]: perform(jobs[0])}
    print("首组", jobs[0], time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        futures = {pool.submit(perform, key): key for key in jobs[1:]}
        for f in as_completed(futures):
            results[futures[f]] = f.result()
            if len(results) % 12 == 0:
                print(len(results), time.time() - started, flush=True)
    periods, assets, days, marks, errors = (
        [row for key in jobs for row in results[key][ix]] for ix in range(5)
    )
    assert len(periods) == len(marks) and len(periods) + len(errors) == len(EXPECTED) * 14
    DEST.mkdir(exist_ok=True, parents=True)
    common = "模型 措施 相位 延迟 复投 年 递补 资金处理 区段 "
    files = {}
    for part, labels, records in [
        (
            "periods",
            "期初 期末 小时 每小时 分钟回撤 最差日 最差小时 最差分钟 平均持仓 成交额 执行费用 资金费 成交笔数 部分 未成交 最高暴露 最大误差 最高净值 最低净值",
            periods,
        ),
        ("assets", "月 合约 价格支出前 执行费用 资金费 净收益", assets),
        ("days", "日序号 当日收益", days),
        ("invalid", "错误", errors),
    ]:
        f = DEST / (part + ".csv")
        names = (common + labels).split()
        assert all(len(r) == len(names) for r in records), part
        write_csv(f, names, records)
        files[f.name] = digest(f)
    f = DEST / "edges.npz"
    np.savez_compressed(f, marks=np.stack(marks))
    files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            inputs=len(EXPECTED),
            periods=len(periods),
            files=files,
            errors=len(errors),
            seconds=time.time() - started,
        ),
    )
    print(len(jobs), len(periods), len(assets), len(days), len(errors), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
