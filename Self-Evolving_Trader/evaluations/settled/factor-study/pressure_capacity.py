from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_flow_gate import signal, CACHED, LIMIT
from pressure_exit_engine import run_year, FailedFill

KEY = "404da18045115d953c1076c0eea90950723e654a88983c38756bbea9482dac25"
PLAN = HOME / "capacity-28.json"
DESIGN = read(PLAN)["design"]
OUTPUT = HOME / "capacity-28"
PREVIOUS = HOME / "participation-27"
KNOWN = {}
ACTIVE = {}
PARENT = DESIGN["候选"]


def load_all():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    meta = read(PREVIOUS / "evidence.json")
    assert all(digest(PREVIOUS / n) == v for n, v in meta["tables"].items())
    table = tab(PREVIOUS / "annual.csv")
    for q in table[(table.费用 == "压力") & (table.连续 == 1) & (table.策略.isin(PARENT))].itertuples():
        key = q.策略, q.来自试验, q.起点, q.延迟, q.复投, q.年, q.递补
        KNOWN[key] = q.起始权益, q.结束权益, q.成交支出, q.成交数
    for key in CASES:
        signal(key)
        src, w, capacity = CACHED.pop(key)
        ACTIVE[key] = src, w[PARENT].copy(), capacity


def evaluate(task):
    idx, phase, lag, fraction, cap = task
    variant = PARENT[idx]
    rule = [0.005, 0.02, 0.02, 0.02][idx]
    assert rule == LIMIT[variant]
    cohort = []
    records = []
    alerts = []
    checks = []
    daily = []
    for cutoff in DESIGN["调整"]:
        available = 10000.0
        stored = None
        earlier = []
        pre = [variant, fraction, cap, cutoff, phase, lag]
        for y, o in CASES:
            if y == 2026 and not o:
                stored = available
            if o:
                available = stored
            first = [*pre, y, o]
            match = variant, fraction, phase, lag, int(cap == 0), y, o
            verify = cutoff == 6 and cap in (0, 10000)
            if available is None:
                if verify:
                    assert match not in KNOWN
                alerts.append([*first, "前期中止"])
                continue
            src, weights, liquid = ACTIVE[y, o]
            args = [available, cap if cap else 10000, int(cap == 0), 7.5, 2.0, 4.0, fraction, rule]
            on = np.arange(len(src.clock)) % 6 == phase
            try:
                stats, curve, _, _ = run_year(src, weights[idx], on, lag, args, False, 7, cutoff, liquid)
            except FailedFill as failure:
                if verify:
                    assert match not in KNOWN, (pre, y, o)
                alerts.append([*first, str(failure)])
                available = None
                continue
            begin = available
            available = begin + curve.sum()
            if verify:
                old, end, fee, trades = KNOWN[match]
                assert int(trades) == int(stats[10])
                deviation = max(abs(end - available), abs(begin - old), abs(stats[7] - fee))
                assert deviation <= 1.0e-6
                checks.append([*first, deviation])
            records.append([*first, begin, available, *stats[:16]])
            if y != 2026:
                earlier.append((curve, stats))
                continue
            assert len(earlier) == 3
            limited = [*earlier, (curve, stats)]
            cat = np.concatenate([q[0] for q in limited])
            nav = 10000.0 + np.r_[0.0, cat.cumsum()]
            assert len(cat) == 34896 and abs(available - nav[-1]) < 1.0e-5
            draw = np.maximum.accumulate(nav)
            dd = 100.0 * (1.0 - nav / draw)
            day = cat.reshape(-1, 24).sum(1)
            growth = np.log(available / 10000.0) / 34896 * 10000.0
            period = 100.0 * day / nav[:-1:24]
            hour = 100.0 * cat / nav[:-1]
            position = sum(st[9] * st[0] for arr, st in limited) / 34896.0
            inactive = sum(st[15] for arr, st in limited)
            cohort.append(
                [
                    *pre,
                    o,
                    available,
                    cat.mean(),
                    dd.max(),
                    day.min(),
                    cat.min(),
                    period.min(),
                    hour.min(),
                    growth,
                    position,
                    np.mean(np.sort(period)[:73]),
                    inactive,
                    *[sum(st[key] for arr, st in limited) for key in (6, 7, 8, 10, 11, 12)],
                ]
            )
            daily.append(day)
    return cohort, records, alerts, checks, daily


def study(n):
    start = time.time()
    load_all()
    print("输入", len(KNOWN), time.time() - start, flush=True)
    tasks = [
        (i, j, k, u, c)
        for i in range(len(PARENT))
        for j in range(6)
        for k in (180, 600)
        for u in DESIGN["参与率"]
        for c in DESIGN["仓位上限"]
    ]
    replies = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        work = {pool.submit(evaluate, t): t for t in tasks}
        for f in as_completed(work):
            replies[work[f]] = f.result()
            if len(replies) % 60 == 0:
                print(len(replies), flush=True)
    positions, records, missing, proven, day = (
        [row for t in tasks for row in replies[t][j]] for j in range(5)
    )
    assert len(proven) == len(KNOWN) and len(records) + len(missing) == len(tasks) * 25
    OUTPUT.mkdir(exist_ok=True, parents=True)
    tables = {}
    startcols = "方案 参与率 资金上限 提前小时 起点 延迟 "
    for label, columns, rows in [
        (
            "annual",
            "年 递补 期初 期末 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓金额 交易成本 资金费 平均持仓 成交数 部分 未成交 未成交额 最高敞口比 超额小时",
            records,
        ),
        ("invalid", "年 递补 原因", missing),
        ("checks", "年 递补 偏差", proven),
        (
            "paths",
            "递补 期末 每小时 最大回撤 最差日 最差小时 日跌幅 小时跌幅 几何基点 平均持仓 尾部收益率 超额小时 调仓额 交易成本 资金费 成交数 部分 未成交",
            positions,
        ),
    ]:
        fields = (startcols + columns).split()
        assert all(len(x) == len(fields) for x in rows)
        file = OUTPUT / (label + ".csv")
        write_csv(file, fields, rows)
        tables[file.name] = digest(file)
    file = OUTPUT / "daily.npz"
    np.savez_compressed(file, cash=np.stack(day))
    tables[file.name] = digest(file)
    frozen(
        OUTPUT / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            tables=tables,
            valid=len(positions),
            maximum=len(tasks) * 10,
            annual=len(records),
            failed=len(missing),
            checks=len(proven),
            duration=time.time() - start,
        ),
    )
    print(
        "持续", len(positions), "验证", len(proven), "年度", len(records), len(missing), time.time() - start
    )


if __name__ == "__main__":
    study(int(sys.argv[1]))
