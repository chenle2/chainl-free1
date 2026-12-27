from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from pressure_audit import HOME, tab
from pressure_marks import reconstruct
from pressure_earlier_history import prices, SYMBOL
from pressure_minute_prices import OUTPUT
from pressure_rebound_budget import setup, measure, FEEDS, DEST as ORIGINAL, GOALS, DRAWDOWN, STUDY

PLAN = HOME / "bounded-52.json"
KEY = "069d1a25eefe284d76adab7afd0be28935be8d7ae5bc3eb4b8008879f4eda826"
SPEC = read(PLAN)["design"]
FOLDER = HOME / "bounded-52"
BARS = {}
TRUTH = {}


def source(y, o):
    return FEEDS[min(FEEDS)] if y == 2022 else GOALS[y, o][0]


def arrange():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    receipt = read(OUTPUT / "register.json")
    assert receipt["source"] == digest(Path(__file__).with_name("pressure_minute_prices.py"))
    for key in list(GOALS):
        file = OUTPUT / f"{key[0]}-{key[1]}.npy"
        assert digest(file) == receipt["files"][file.name]
        BARS[key] = np.ascontiguousarray(np.load(file, allow_pickle=False, mmap_mode="r")[:, :, :, 0])
    data = source(2022, 0)
    early = np.full((8760, 60, 20), np.nan)
    for a, b in data.spans:
        quotes = prices(utc(data.clock[a])[:7])
        for j, name in enumerate(data.symbols[a]):
            n = int(data.hour[a:b, j, 5].sum())
            early[a : a + n, :, j] = quotes.markets[name].bars[: n * 60, 3].reshape(-1, 60)
    BARS[2022, 0] = early
    old = read(ORIGINAL / "proof.json")
    assert digest(ORIGINAL / "annual.csv") == old["files"]["annual.csv"]
    file = tab(ORIGINAL / "annual.csv")
    use = file[
        file.方案.isin(SPEC["方案"])
        & (file.参与率 == 0.01)
        & (file.高成本 == 0)
        & ((file.年 != 2022) | (file.终止价 == min(FEEDS)))
        & file.措施.isin(SPEC["措施"])
    ]
    for r in use.itertuples():
        key = r.方案, r.相位, r.延迟, r.复投, r.年, r.递补, r.措施
        TRUTH[key] = r.期初, r.期末, r.成交数, r.交易成本, r.终止价
    assert len(TRUTH) == 2 * 2 * 2 * 2 * 6 * len(SPEC["措施"])


def one(key):
    version, phase, delay, wealth, y, o, action = key
    src = source(y, o)
    initial, end, cnt, cost, delivery = TRUTH[key]
    metrics, net, _, detail, _ = measure(
        (version, phase, delay, wealth, 0.01, 0, action), y, o, delivery, initial, True
    )
    assert abs(initial + net.sum() - end) < 1.0e-5 and metrics[10] == cnt and abs(metrics[7] - cost) < 1.0e-5
    nav, gross, largest, proof = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        detail,
        BARS[y, o],
        delay // 60,
        0.01,
        wealth,
        initial,
        10000.0,
    )
    np.testing.assert_allclose(nav[59::60], initial + net.cumsum(), rtol=0.0, atol=1.0e-5)
    assert np.isfinite(nav).all()
    full = np.r_[initial, nav]
    drawdown = np.max(1.0 - full / np.maximum.accumulate(full)) * 100.0
    good = nav > 0.0
    origins = full[:-60]
    change = full[60:] / origins - 1.0
    lowest = int(change.argmin())
    ts = int(src.clock[0])
    totals = [
        *key,
        initial,
        end,
        len(net),
        nav.min(),
        drawdown,
        100.0 * change[lowest],
        ts + lowest * 60,
        100.0 * np.min(np.diff(full) / full[:-1]),
        np.sum(~good),
        np.max(gross[good] / nav[good]),
        np.max(largest[good] / nav[good]),
        max(proof[2:]),
    ]
    return totals, detail, initial + np.r_[0.0, net.cumsum()[:-1]]


def group(job):
    model, p, lag, invest, year, o = job
    src = source(year, o)
    balances = []
    events = []
    losses = []
    coins = []
    missing = None
    positions = None
    for action in SPEC["措施"]:
        key = (*job, action)
        aggregate, lines, before = one(key)
        balances.append(aggregate)
        if not action:
            missing = lines
            positions = before
            continue
        change = lines[:, :, 5] - missing[:, :, 5]
        flags = DRAWDOWN[year, o][action] > 0.0
        window = STUDY["规则"][action][2]
        cumulative = change.sum(1)
        daily = cumulative.reshape(-1, 24).sum(1)
        for d in np.unique(np.r_[daily.argsort()[:3], daily.argsort()[-3:]]):
            worst = change[24 * d : 24 * d + 24].sum(0)
            j = int(np.argmax(abs(worst)))
            losses.append([*key, int(src.clock[d * 24]), daily[d], src.symbols[d * 24, j], worst[j]])
        for a, b in src.spans:
            periods = flags[a:b]
            start = periods & ~np.vstack((np.zeros_like(periods[:1]), periods[:-1]))
            delta = change[a:b].sum(0)
            names = src.symbols[a]
            for j in range(20):
                if abs(delta[j]) < 1.0e-9 and not np.any(periods[:, j]) and names[j] != SYMBOL:
                    continue
                coins.append(
                    [
                        *key,
                        int(src.clock[a]),
                        names[j],
                        delta[j],
                        int(periods[:, j].sum()),
                        int(start[:, j].sum()),
                        float(change[a:b, j][periods[:, j]].sum()),
                        float(missing[a:b, j, 5].sum()),
                        float(lines[a:b, j, 5].sum()),
                    ]
                )
            for i, j in np.argwhere(start):
                t = a + i
                if t >= a + 2:
                    known = src.hour[t - 2, j, 1]
                else:
                    known = None
                old = missing[t - 1, j, 1] if i else 0.0
                new = lines[t - 1, j, 1] if i else 0.0
                decision = int(src.clock[t])
                stop = min(b, t + window)
                events.append(
                    [
                        *key,
                        decision,
                        names[j],
                        known,
                        positions[t],
                        before[t],
                        old,
                        new,
                        missing[t, j, 1],
                        lines[t, j, 1],
                        change[t, j],
                        stop - t,
                        change[t:stop, j].sum(),
                    ]
                )
    return balances, events, coins, losses


def main(n):
    start = time.time()
    arrange()
    jobs = sorted(set(k[:-1] for k in TRUTH))
    out = {jobs[0]: group(jobs[0])}
    print("首批", list(map(len, out[jobs[0]])), time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        futures = {pool.submit(group, k): k for k in jobs[1:]}
        for f in as_completed(futures):
            out[futures[f]] = f.result()
            if len(out) % 12 == 0:
                print(len(out), time.time() - start, flush=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    columns = "方案 相位 延迟 复投 年 递补 措施 "
    evidence = {}
    for j, (label, fields) in enumerate(
        [
            (
                "minute",
                "期初 期末 小时 分钟最低 分钟回撤 滚动最差小时 起始时刻 最差分钟 非正 高占用 个币最高占用 最大差",
            ),
            (
                "events",
                "时刻 合约 参考 旧本金 新本金 原先持有 试验持有 原版成交后 试验成交后 当时差 后续小时 累计差",
            ),
            ("assets", "月初 合约 增量 限制小时 触发次 当时差 原净收益 新净收益"),
            ("days", "日期 当日差 最大影响合约 合约差"),
        ]
    ):
        table = [row for job in jobs for row in out[job][j]]
        header = (columns + fields).split()
        assert all(len(r) == len(header) for r in table)
        path = FOLDER / (label + ".csv")
        write_csv(path, header, table)
        evidence[path.name] = digest(path)
    frozen(
        FOLDER / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            tables=evidence,
            accounts=len(TRUTH),
            seconds=time.time() - start,
        ),
    )
    print("核验完成", len(TRUTH), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
