from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from pressure_audit import CASES, tab
from pressure_impact import CACHED, ORIGINAL, signal, verify, DIR as SOURCE, SPEC as PRIOR, LIMIT
from pressure_minute_prices import OUTPUT
from pressure_audit import HOME
from pressure_shock_engine import run_year, FailedFill

DIR = HOME / "shock-36"
PLAN = HOME / "shock-36.json"
KEY = "7aca0473d03f428353d9c262c267d8a725f6ea05bbdb06e3ad0cbb19c6b71e67"
SPEC = read(PLAN)["design"]
BOOK = {}
RECORD = {}
CHECK = DIR / "accounts"
CRASH = 1760054400


def prepare():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    verify()
    tag = read(OUTPUT / "register.json")
    assert tag["source"] == digest(Path(__file__).with_name("pressure_minute_prices.py"))
    for key in CASES:
        signal(key)
        f = OUTPUT / f"{key[0]}-{key[1]}.npy"
        assert digest(f) == tag["files"][f.name]
        BOOK[key] = np.load(f, mmap_mode="r", allow_pickle=False)
    data = tab(SOURCE / "annual.csv")
    rows = data[
        (data.策略.isin(SPEC["策略"]))
        & (data.参与率.isin(SPEC["参与率"]))
        & (data.费用 == "压力")
        & (data.退出 == 19)
        & (data.仓位上限 == 10000)
    ]
    for r in rows.itertuples():
        RECORD[r.策略, r.参与率, r.起点, r.延迟, r.复投, r.连续, r.年, r.递补] = (
            r.起始权益,
            r.结束权益,
            r.成交数,
            r.成交支出,
        )
    assert len(RECORD) == 2880


def annual(key, portfolio, method, p, lag, fraction, invest, cash):
    data, plans, _ = CACHED[key]
    fees = [cash, 10000.0, invest, 7.5, 2.0, 4.0, fraction, LIMIT[portfolio]]
    active = np.arange(len(data.clock)) % 6 == p
    limit = ORIGINAL[key[0], key[1], lag, fraction][7]
    w = plans[PRIOR["方案"].index(portfolio)]
    arm = (method - 1) % 3 if method else 0
    mask = (data.clock >= CRASH) & (data.clock < CRASH + 172800)
    allow = np.ones(len(data.clock), dtype=bool) if arm == 0 else ~mask if arm == 1 else mask
    return run_year(data, w, active, lag, fees, False, 1, 2, limit, BOOK[key], SPEC["预设"][method], allow)


def process(job):
    model, frac, phase, delay, investment = job
    ident = f"{model}-{int(frac * 1000)}-{phase}-{delay}-{investment}"
    dest = CHECK / ident
    dest.mkdir(parents=True, exist_ok=True)
    stamp = dest / "evidence.json"
    calendar = []
    exceptions = []
    proofs = []
    trades = []
    runs = []
    days = []
    for action, params in enumerate(SPEC["预设"]):
        baseline = {}
        for follow in (0, 1):
            carry = 10000.0
            snapshot = None
            pieces = []
            counts = []
            for y, o in CASES:
                ref = (*job, follow, y, o)
                begin = [*job, action, follow, y, o]
                if y == 2026 and not o:
                    snapshot = carry
                if o:
                    carry = snapshot
                if not follow:
                    carry = 10000.0
                if carry is None:
                    exceptions.append([*begin, "上期中止"])
                    continue
                src = CACHED[y, o][0]
                try:
                    if follow and carry == 10000.0 and (y, o) in baseline:
                        stats, net, _, signals = baseline[y, o]
                    else:
                        stats, net, _, signals = annual(
                            (y, o), model, action, phase, delay, frac, investment, carry
                        )
                        if not follow and y == 2023:
                            baseline[y, o] = (stats, net, _, signals)
                except FailedFill as exc:
                    if action == 0:
                        raise
                    exceptions.append([*begin, str(exc)])
                    carry = None
                    continue
                if action == 0:
                    before, final, num, fee = RECORD[ref]
                    assert (
                        stats[10] == num
                        and abs(before - carry) < 1.0e-5
                        and abs(stats[7] - fee) < 1.0e-5
                        and abs(carry + net.sum() - final) < 1.0e-5
                    )
                    proofs.append(
                        [*begin, len(net), num, abs(carry + net.sum() - final), abs(stats[7] - fee)]
                    )
                where = np.flatnonzero(signals[:, 0] > 0.0)
                for idx in where:
                    entry = signals[idx]
                    assert entry[4] == entry[0] + delay / 60
                    assert abs(entry[9] - entry[10] + entry[8] - entry[11]) < 1.0e-6
                    trades.append([*begin, int(src.clock[idx]), *entry])
                totals = [len(where), int((signals[:, 7] > 1.0e-7).sum()), *signals[:, 7:13].sum(0)]
                calendar.append([*begin, carry, carry + net.sum(), *stats[:16], *totals])
                raised = carry + net.sum()
                if y < 2026:
                    pieces.append((carry, net))
                    counts.append(totals)
                    carry = raised
                    continue
                if len(pieces) < 3:
                    continue
                curve = [*pieces, (carry, net)]
                initial = np.concatenate([start + np.r_[0.0, a.cumsum()[:-1]] for start, a in curve])
                amount = np.concatenate([a for start, a in curve])
                dd = 0.0
                for base, a in [(10000.0, amount)] if follow else curve:
                    nav = base + np.r_[0.0, a.cumsum()]
                    dd = max(dd, 100.0 * max(1.0 - nav / np.maximum.accumulate(nav)))
                daily = amount.reshape(-1, 24).sum(1)
                day_ret = daily / initial[::24]
                instant = amount / initial
                assert len(amount) == 34896
                runs.append(
                    [
                        *job,
                        action,
                        follow,
                        o,
                        amount.mean(),
                        amount.sum(),
                        dd,
                        daily.min(),
                        amount.min(),
                        100.0 * day_ret.min(),
                        100.0 * instant.min(),
                        np.log1p(instant).mean() * 1.0e4,
                        *np.sum(np.asarray([*counts, totals]), axis=0),
                    ]
                )
                days.append(daily)
    assert len(calendar) + len(exceptions) == 100 and len(proofs) == 10 and len(runs) == len(days)
    prefix = "策略 参与率 起点 延迟 复投 动作 连续 "
    header = prefix + "年 递补 "
    features = " 触发数 成交次数 保护名义额 执行支出 当时点净增量 价格差 准备金差 订单数"
    files = {}
    for label, cols, items in [
        (
            "annual",
            header
            + "期初 期末 小时 净收益 每小时 回撤 最差小时 最差日 调仓金额 交易成本 资金费 平均持仓 成交数 部分 未成交 未成交额 最高持仓占比 暴露超额小时"
            + features,
            calendar,
        ),
        (
            "events",
            header
            + "整点 分钟 峰值 当时浮盈 当时本金 最早成交分钟 请求金额 成交分钟 成交额 执行支出 首小时增量 价格差 退出准备金差 订单数",
            trades,
        ),
        (
            "paths",
            prefix + "递补 每小时 净收益 回撤 最差日 最差小时 日跌幅 小时跌幅 几何基点" + features,
            runs,
        ),
        ("controls", header + "小时 成交数 期末偏差 成本偏差", proofs),
        ("issues", header + "原因", exceptions),
    ]:
        f = dest / (label + ".csv")
        fields = cols.split()
        assert all(len(r) == len(fields) for r in items), label
        write_csv(f, fields, items)
        files[f.name] = digest(f)
    daily_file = dest / "days.npz"
    np.savez_compressed(daily_file, data=np.stack(days))
    files[daily_file.name] = digest(daily_file)
    frozen(
        stamp,
        dict(plan=KEY, program=digest(Path(__file__)), files=files, valid=len(calendar), bad=len(exceptions)),
    )
    return ident, digest(stamp), len(calendar), len(exceptions), len(trades)


def main(n):
    start = time.time()
    prepare()
    result = process((41, 0.01, 3, 600, 1))
    print("试算", result, flush=True)
    if not n:
        return
    jobs = [
        (m, f, p, d, inv)
        for m in SPEC["策略"]
        for f in SPEC["参与率"]
        for p in range(6)
        for d in (180, 600)
        for inv in (0, 1)
    ]
    inventory = {result[0]: result[1]}
    logs = [result[2:]]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(process, j) for j in jobs if j != (41, 0.01, 3, 600, 1)]):
            item = f.result()
            inventory[item[0]] = item[1]
            logs.append(item[2:])
            if len(logs) % 12 == 0:
                print(len(logs), time.time() - start, flush=True)
    totals = np.sum(np.asarray(logs), axis=0).tolist()
    assert sum(totals[:2]) == 28800 and len(inventory) == 288
    frozen(
        DIR / "verified.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_shock_engine.py")),
            raw=digest(OUTPUT / "register.json"),
            groups=inventory,
            rows=totals,
            elapsed=time.time() - start,
        ),
    )
    print("总计", totals, time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
