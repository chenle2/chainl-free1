from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_turnover_tilt import setup, measure, observations, price_history, DEST as BASE
from pressure_prepared import STORAGE, view_at
from pressure_minute_prices import OUTPUT
from pressure_attribution import review
from pressure_close_ledger import detailed
from pressure_marks import reconstruct
from normalized_2022 import prices

KEY = "b110556a80141a19b165441a14eec13ba5fe1e847491b321182ac2017820d3e5"
PLAN = HOME / "coverage-59.json"
STUDY = read(PLAN)["design"]
ROOT = HOME / "coverage-59"
DATA = {}
TRUTH = {}
SEASONS = [(2022, 0), *CASES]


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    source = read(BASE / "proof.json")
    assert source["script"] == digest(Path(__file__).with_name("pressure_turnover_tilt.py"))
    assert source["files"]["annual.csv"] == digest(BASE / "annual.csv")
    year = tab(BASE / "annual.csv")
    wanted = year[
        (year.年.ne(2022) | year.终止价.eq(0.0068))
        & year.方案.isin(STUDY["方案"])
        & year.措施.isin(STUDY["措施"])
        & (year.参与率 == 0.01)
        & (year.高成本 == 0)
    ]
    for r in wanted.itertuples():
        TRUTH[r.方案, r.相位, r.延迟, r.复投, r.措施, r.年, r.递补] = (
            r.期初,
            r.期末,
            r.成交数,
            r.交易成本,
            r.终止价,
        )
    assert len(TRUTH) == len(STUDY["措施"]) * 96
    for key in SEASONS:
        y, o = key
        src = STORAGE[key][0]
        if y == 2022:
            mark = np.full((8760, 60, 20), np.nan)
            for a, b in src.spans:
                feed = prices(utc(src.clock[a])[:7])
                for col, name in enumerate(src.symbols[a]):
                    length = int(src.hour[a:b, col, 5].sum())
                    mark[a : a + length, :, col] = feed.markets[name].bars[: 60 * length, 3].reshape(-1, 60)
        else:
            path = OUTPUT / f"{y}-{o}.npy"
            assert digest(path) == read(OUTPUT / "register.json")["files"][path.name]
            mark = np.ascontiguousarray(np.load(path, mmap_mode="r", allow_pickle=False)[:, :, :, 0])
        context = []
        records = observations(key, src)
        for (left, right), (close, volume) in zip(src.spans, price_history(key, src), strict=True):
            ids = np.arange(958, 958 + right - left)
            last = close[ids]
            btc = list(src.symbols[left]).index("BTCUSDT")
            returns = last / close[ids - 24] - 1.0
            changes = last / close[ids - 6] - 1.0
            average = np.mean(returns, axis=1)
            breadth = np.mean(returns > 0.0, axis=1)
            deviation = np.std(returns, axis=1)
            weekly = last[:, btc] / close[ids - 168, btc] - 1.0
            market = np.column_stack((average, breadth, deviation, weekly))
            repeated = np.broadcast_to(market[:, None, :], (right - left, 20, 4))
            context.append(
                np.concatenate(
                    (
                        repeated,
                        returns[:, :, None],
                        changes[:, :, None],
                        records[left:right, :, [0, 1, 3, 9, 12, 13]],
                    ),
                    axis=2,
                )
            )
        state = np.vstack(context)
        path = ROOT / f"context-{y}-{o}.npz"
        np.savez_compressed(path, clock=src.clock, state=state, symbols=src.symbols[src.spans[:, 0]])
        DATA[key] = mark, state, digest(path)


def rescore(src, trade, impact):
    n = len(trade)
    stop = impact[:, 10].astype(int)
    month = impact[:, 11].astype(int)
    column = trade[:, 2].astype(int)
    end = src.spans[month, 1]
    quantity = trade[:, 3] * trade[:, 4]
    payments = np.cumsum(src.hour[:, :, 2], axis=0)
    results = []
    for horizon in (1, 3, 6, 24):
        t = stop + horizon - 1
        idx = np.minimum(t, len(src.clock) - 1)
        ok = (
            (t < end - 1)
            & (trade[:, 13] != 3)
            & (src.hour[stop, column, 5] > 0)
            & (src.hour[idx, column, 5] > 0)
        )
        mark = src.hour[idx, column, 1]
        volume = src.hour[idx, column, 3]
        tick = src.hour[idx, column, 4]
        gross = abs(quantity) * mark
        cost = gross * (
            0.00095
            + 0.0002 * np.sqrt(gross / np.maximum(1.0, volume * 0.001))
            + 0.5 * np.maximum(0.0004, tick / mark)
        )
        carry = quantity * (payments[idx, column] - payments[stop, column])
        margin = quantity * (mark - trade[:, 6]) + trade[:, 9] - cost - carry
        results.append(np.where(ok, margin, np.nan))
    result = np.stack(results, axis=1)
    assert result.shape == (n, 4) and not np.isinf(result).any()
    return result


def annual(job):
    model, phase, delay, wealth, act, year, other = job
    init, finish, count, debit, price = TRUTH[job]
    key = year, other
    src = view_at(key, price)
    tape, state, _ = DATA[key]
    cfg = (model, phase, delay, wealth, 0.01, 0, act)
    totals, net, _, execution, _ = measure(cfg, year, other, price, init, True)
    assert abs(net.sum() + init - finish) < 1.0e-5 and totals[10] == count and abs(debit - totals[7]) < 1.0e-5
    nav, position, largest, check = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        execution,
        tape,
        delay // 60,
        0.01,
        wealth,
        init,
        10000.0,
    )
    np.testing.assert_allclose(nav[59::60], init + net.cumsum(), rtol=0.0, atol=1.0e-5)
    assert np.isfinite(nav).all() and nav.min() > 0.0
    result = review(src, execution, phase, 2, (2.0, 7.5))
    statement = result["exits"]
    actual = detailed(src, execution, statement)
    follow = rescore(src, statement, actual)
    np.testing.assert_allclose(result["hourly"][:, 1], net, atol=1.0e-6, rtol=0.0)
    pnl = statement[:, 11]
    assert abs(pnl.sum() - net.sum()) < 1.0e-5
    indices = actual[:, 8].astype(int)
    peer = statement[:, 2].astype(int)
    ref = state[indices, peer]
    folder = ROOT / "books" / f"{year}-{other}"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / ("-".join(map(str, job[:5])) + ".npz")
    np.savez_compressed(
        file,
        **result,
        attribution=actual,
        follow=follow,
        spans=src.spans,
        symbols=src.symbols[src.spans[:, 0]],
        volume=execution[:, :, 1],
        target=execution[:, :, 0],
        gains=execution[:, :, 5],
    )
    losses = pnl < -1.0e-9
    error = np.max(abs(actual[:, :7].sum(1) - pnl), initial=0.0)
    ledger = [
        *job,
        str(file.relative_to(ROOT)),
        digest(file),
        len(pnl),
        losses.sum(),
        net.sum(),
        error,
        max(check[2:]),
        np.max(position / nav),
        np.max(largest / nav),
        int(statement[:, 12].sum()),
        np.sum(pnl[losses]),
        *np.bincount(actual[losses, 7].astype(int), minlength=7),
    ]
    periods = []
    for sign in [-1, 1]:
        base = statement[:, 3] == sign
        for market, mask in [
            ("全部", base),
            ("上涨", base & (ref[:, 1] >= 0.7)),
            ("下跌", base & (ref[:, 1] <= 0.3)),
            ("分化", base & (ref[:, 1] > 0.3) & (ref[:, 1] < 0.7)),
            ("BTC周跌", base & (ref[:, 3] < 0.0)),
            ("BTC周涨", base & (ref[:, 3] >= 0.0)),
        ]:
            lost = mask & losses
            keep = []
            for k in range(4):
                value = follow[lost, k]
                available = value[np.isfinite(value)]
                keep.extend([len(available), sum(available > 0.0), available.sum()])
            periods.append(
                [
                    *job,
                    sign,
                    market,
                    int(mask.sum()),
                    int(lost.sum()),
                    pnl[mask].sum(),
                    pnl[lost].sum(),
                    *(actual[lost, :7].sum(0)),
                    *keep,
                ]
            )
    return ledger, periods, nav


def risk_table(job, nav, start, label):
    cash = np.r_[10000.0, nav]
    one = cash[1:] / cash[:-1] - 1.0
    hour = cash[60:] / cash[:-60] - 1.0
    loss = 1.0 - cash / np.maximum.accumulate(cash)
    return [
        *job,
        label,
        len(nav),
        nav[-1],
        100 * loss.max(),
        int(start + loss.argmax() * 60),
        100 * hour.min(),
        int(start + hour.argmin() * 60),
        100 * one.min(),
        int(start + one.argmin() * 60),
        nav.min(),
    ]


def group(job):
    ledgers = []
    history = []
    reports = []
    before = []
    for year, o in SEASONS:
        records, scenes, nav = annual((*job, year, o))
        ledgers.append(records)
        history.extend(scenes)
        start = int(STORAGE[year, o][0].clock[0])
        if year == 2022:
            reports.append(risk_table(job, nav, start, "2022"))
        elif year < 2026:
            before.append(nav)
        else:
            path = np.concatenate([*before, nav])
            assert len(path) == 34896 * 60
            anchor = int(STORAGE[2023, 0][0].clock[0])
            reports.append(risk_table(job, path, anchor, "替换" if o else "原池"))
    return ledgers, history, reports


def main(n):
    start = time.time()
    ROOT.mkdir(parents=True, exist_ok=True)
    prepare()
    cases = sorted(set(k[:-2] for k in TRUTH))
    checked = {cases[0]: group(cases[0])}
    print("首组", cases[0], time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        queue = {pool.submit(group, k): k for k in cases[1:]}
        for result in as_completed(queue):
            checked[queue[result]] = result.result()
            if len(checked) % 8 == 0:
                print(len(checked), time.time() - start, flush=True)
    accounts, scenes, details = ([r for k in cases for r in checked[k][i]] for i in range(3))
    assert len(accounts) == len(TRUTH)
    base = "方案 相位 延迟 复投 措施 "
    prefix = base + "年 递补 "
    files = {f"context-{y}-{o}.npz": DATA[y, o][2] for y, o in SEASONS}
    parts = "市场 选币 成交时点 滑点 手续费 资金费 终止"
    for label, headers, items in [
        (
            "index",
            prefix + "文件 摘要 平仓 亏损 净收益 归因差 分钟差 组合占比 个币占比 毛利转负 负收益 " + parts,
            accounts,
        ),
        (
            "regimes",
            prefix
            + "方向 状态 笔数 负记录 收益 负收益 "
            + parts
            + " "
            + " ".join(f"{k}小时{s}" for k in [1, 3, 6, 24] for s in ["数", "改善", "累计变化"]),
            scenes,
        ),
        (
            "risk",
            base + "样本 分钟数 期末 分钟回撤 回撤时刻 最差一小时 最差小时起点 最差一分钟 最差分钟起点 最低",
            details,
        ),
    ]:
        path = ROOT / (label + ".csv")
        cols = headers.split()
        assert all(len(r) == len(cols) for r in items)
        write_csv(path, cols, items)
        files[path.name] = digest(path)
    frozen(
        ROOT / "overview.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            ledgers=len(accounts),
            trades=int(sum(r[9] for r in accounts)),
            losses=int(sum(r[10] for r in accounts)),
            tables=files,
            seconds=time.time() - start,
        ),
    )
    print(
        "归因核验结束",
        len(accounts),
        sum(r[9] for r in accounts),
        sum(r[10] for r in accounts),
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
