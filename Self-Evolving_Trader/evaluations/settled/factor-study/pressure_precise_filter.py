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
from pressure_audit import HOME, CASES, tab
from pressure_advance import CHECK, DIR as SOURCE, CACHED, BOOK, ORIGINAL, prepare
from pressure_precise_engine import run_year

PLAN = HOME / "precision-42.json"
KEY = "2fa2338ebe653ccab59a9292d466fedd2bb02510c35806a427eabc692922b603"
DESIGN = read(PLAN)["design"]
DIR = HOME / "precision-42"
INDEX = {}


def setup():
    assert KEY == digest(PLAN) and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    prepare()
    files = read(SOURCE / "verified.json")["groups"]
    for name, expected in files.items():
        folder = CHECK / name
        assert digest(folder / "evidence.json") == expected
        saved = read(folder / "evidence.json")
        assert saved["files"]["annual.csv"] == digest(folder / "annual.csv")
        prior = tab(folder / "annual.csv")
        for k in prior[(prior.动作 == 1) & (prior.连续 == 1)].itertuples():
            key = (k.策略, k.参与率, k.起点, k.延迟, k.复投, k.年, k.递补)
            INDEX[key] = k.期初, k.期末, k.成交数, k.交易成本, k.资金费, k.触发数, k.订单数
    assert len(INDEX) == 1440


def check(key):
    idx, fraction, p, delay, flag = key
    paths = []
    results = []
    baseline = {}
    for eps in DESIGN["浮盈界限"]:
        equity = 10000.0
        yearly = []
        saved = None
        for y, o in CASES:
            if o:
                assert saved is not None
                equity = saved
            elif y == 2026:
                saved = equity
            src, weights, _ = CACHED[y, o]
            cfg = [equity, 10000.0, flag, 7.5, 2.0, 4.0, fraction, 0.02]
            depth = ORIGINAL[y, o, delay, fraction][7]
            stats, hour, _, log = run_year(
                src,
                weights[idx],
                np.arange(len(src.clock)) % 6 == p,
                delay,
                cfg,
                False,
                1,
                2,
                depth,
                BOOK[y, o],
                [1, 0.05, 0.0, 0.5],
                np.ones(len(src.clock), bool),
                eps,
            )
            endings = equity + hour.sum()
            records = [
                equity,
                endings,
                stats[10],
                stats[7],
                stats[8],
                int((log[:, 0] > 0.0).sum()),
                int(log[:, 12].sum()),
            ]
            if eps == 0:
                np.testing.assert_allclose(records, INDEX[(*key, y, o)], atol=1.0e-5, rtol=0.0)
                baseline[y, o] = hour.copy()
            change = hour - baseline[y, o]
            affected = np.flatnonzero(abs(change) > 1.0e-7)
            results.append(
                [
                    *key,
                    eps,
                    y,
                    o,
                    *records,
                    change.sum(),
                    abs(change).max(),
                    len(affected),
                    int(src.clock[affected[0]]) if len(affected) else 0,
                ]
            )
            equity = endings
            if y < 2026:
                yearly.append((hour, change))
                continue
            pnl = np.concatenate([item[0] for item in yearly] + [hour])
            delta = np.concatenate([item[1] for item in yearly] + [change])
            nav = 10000 + np.r_[0.0, pnl.cumsum()]
            risk = 100 * max(1 - nav / np.maximum.accumulate(nav))
            days = pnl.reshape(-1, 24).sum(1)
            paths.append(
                [
                    *key,
                    eps,
                    o,
                    pnl.mean(),
                    delta.mean(),
                    delta.sum(),
                    risk,
                    100 * min(days / nav[:-1:24]),
                    100 * min(pnl / nav[:-1]),
                ]
            )
    return paths, results


def main(n):
    started = time.time()
    setup()
    sets = sorted(set(k[:-2] for k in INDEX))
    outlines, annual = check(sets[0])
    print("首组", len(annual), flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(check, job) for job in sets[1:]]):
            p, a = f.result()
            outlines.extend(p)
            annual.extend(a)
            if len(annual) % 600 == 0:
                print(len(annual), time.time() - started, flush=True)
    assert len(annual) == 7200 and len(outlines) == 2880
    DIR.mkdir(exist_ok=True, parents=True)
    proof = {}
    for label, names, rows in [
        ("paths", "递补 每小时 每小时差 组合差 最大回撤 最差日 最差小时", outlines),
        (
            "annual",
            "年 递补 初始 结余 交易笔数 费用 资金费 触发 订单 净增量 最大差 变化小时 首次不同",
            annual,
        ),
    ]:
        path = DIR / (label + ".csv")
        headers = ("策略 参与率 起点 延迟 复投 利润门槛 " + names).split()
        assert all(len(row) == len(headers) for row in rows)
        write_csv(path, headers, sorted(rows))
        proof[path.name] = digest(path)
    frozen(
        DIR / "proof.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_precise_engine.py")),
            tables=proof,
            seconds=time.time() - started,
        ),
    )
    print("总计", len(outlines), len(annual), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
