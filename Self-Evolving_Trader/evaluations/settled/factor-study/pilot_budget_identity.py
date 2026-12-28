from __future__ import annotations
import time
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from pressure_audit import HOME, tab
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pilot_margin import setup
from pilot_capped import settings, DEST as ORIGINAL, ORDER, SPOT
from pilot_bound_ledger import run
from pressure_shock_orders import STORAGE, FEED, PRICES, WEIGHTS
from pressure_prepared import view_at

DEST = HOME / "budget-identity-116"
PLAN = DEST.with_suffix(".json")
KEY = "6084b7a49e2ab0fdb210c3fc8da6a2048ae8149cbbdaf9401de47d14d96d2e35"
RULES = read(PLAN)["design"]
LATER = HOME / "margin-stress-115"
BENCH = {}


def init():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    for directory, mode in [(ORIGINAL, 0), (LATER, 4)]:
        path = directory / "annual.csv"
        assert digest(path) == read(directory / "proof.json")["files"][path.name]
        data = tab(path)
        if mode == 0:
            keep = data[(data.方式 == 2) & (data.进场分钟.isin(RULES["进场"]))]
        else:
            keep = data[
                (data.名义倍数 == 1)
                & (data.日损倍数 == 1)
                & (data.逐仓倍数 == 1)
                & (data.进场分钟.isin(RULES["进场"]))
                & (data.年 > 0)
            ]
        for r in keep.itertuples():
            idx = (mode, r.进场分钟, r.高费用, r.退出等待, r.年, r.递补)
            BENCH[idx] = np.array([r.期初, r.期末, r.每小时, r.手续费, r.资金费])
    assert len(BENCH) == 96


def simulate(job):
    mode, minute, fee, lag = job
    config = settings((2, 24, minute, fee, lag))
    caps = np.asarray(RULES["对照"][mode], dtype=float)
    reports = []
    audits = []
    problems = []
    current = {}
    for year, alt in [(2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]:
        token = year, alt
        state = (80.0, -1, 80.0, False) if year < 2024 else current[year - 1]
        src = view_at(token, 0.0068 if year == 2022 else 0.0)
        profile = np.zeros(20)
        profile[0] = 100.0
        profile[10:15] = [0.005, 0.01, 0.025, 0.05, 0.10]
        positions = WEIGHTS[year, alt, 56][52]
        failure, point, end, cash, books, values, count, events = run(
            src.clock,
            src.spans,
            src.lot,
            src.hour,
            FEED[token],
            PRICES[token],
            positions,
            STORAGE[token][4][8],
            SPOT[token],
            ORDER[token],
            config,
            *state,
            True,
            1.0,
            1.0,
            profile,
            True,
            caps,
        )
        assert not failure
        if not alt:
            current[year] = (end, int(books[-1, 14]), float(books[-1, 15]), bool(books[-1, 10]))
        head = [*job, *token]
        periods = np.array(
            [state[0], end, (end - state[0]) / len(books), books[:, 2].sum(), books[:, 3].sum()]
        )
        if mode in (0, 4):
            error = periods - BENCH[tuple(head)]
            np.testing.assert_allclose(error, 0.0, atol=1.0e-7, rtol=0.0)
            audits.append([*head, *error])
        idx = events[:, 2] == 0
        maximum = abs(events[idx, 3] * events[idx, 4]).max(initial=0.0)
        reports.append([*head, *periods, count[4], books[:, 8].max(), maximum, books[:, 7].sum()])
        for e in events[idx]:
            if abs(e[3] * e[4]) <= 6.0:
                continue
            h = int((e[0] - src.clock[0]) // 3600)
            problems.append([*head, int(e[0]), src.symbols[h, int(e[1])], e[3], e[4], abs(e[3] * e[4])])
    return reports, audits, problems


def main(n):
    start = time.time()
    init()
    jobs = [
        (i, lag, fee, wait)
        for i in range(5)
        for lag in RULES["进场"]
        for fee in RULES["高费用"]
        for wait in RULES["延迟"]
    ]
    results = {jobs[0]: simulate(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        queries = {pool.submit(simulate, k): k for k in jobs[1:]}
        for f in as_completed(queries):
            results[queries[f]] = f.result()
    rows, checks, exceptions = ([r for k in jobs for r in results[k][i]] for i in range(3))
    columns = "方案 时点 费用 等待 年 递补 "
    assert len(checks) == 96
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for label, head, lines in [
        ("reports", columns + "期初 期末 每小时 手续费 资金费 额度限制 最大持仓 单笔最高 开仓数", rows),
        ("checks", columns + "期初差 期末差 小时差 费用差 资金差", checks),
        ("orders", columns + "时刻 合约 数量 价格 金额", exceptions),
    ]:
        p = DEST / (label + ".csv")
        write_csv(p, head.split(), lines)
        files[p.name] = digest(p)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            code=digest(Path(__file__).with_name("pilot_bound_ledger.py")),
            files=files,
            seconds=time.time() - start,
        ),
    )
    print("年度对照", len(rows), len(checks), len(exceptions), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
