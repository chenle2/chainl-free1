from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import sys
import time
import numpy as np
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_flow_gate import LIMIT
from pressure_impact import CACHED, ORIGINAL, signal, verify, DIR as SOURCE, SPEC as PRIOR
from pressure_liquid_engine import run_year
from pressure_marks import reconstruct
from pace_study import restored, early_prices

KEY = "10784f20fb6e761d5cbe85dd5a876cf45dd03434ac80d4ee2ad86a10444502de"
PLAN = HOME / "minute-path-33.json"
OUT = HOME / "minute-path-33"
SPEC = read(PLAN)["design"]
PRICES = {}
TRUTH = {}


def setup(y, o):
    signal((y, o))
    src = CACHED[y, o][0]
    get = early_prices if y == 2023 else restored
    rates = np.full((len(src.clock), 60, 20), np.nan)
    for a, b in src.spans:
        feed = get(utc(src.clock[a])[:7])
        for j, symbol in enumerate(src.symbols[a]):
            entry = feed.markets[symbol]
            assert entry.opening == src.clock[a] and len(entry.bars) % 60 == 0
            end = a + len(entry.bars) // 60
            raw = entry.bars[:, 3].reshape(-1, 60)
            np.testing.assert_allclose(raw[:, -1], src.hour[a:end, j, 1], rtol=1e-7, atol=1e-8)
            rates[a:end, :, j] = raw
    get.cache_clear()
    PRICES[y, o] = rates


def evidence():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == s for k, s in read(PLAN)["inputs"].items())
    verify()
    meta = read(SOURCE / "evidence.json")
    assert digest(SOURCE / "annual.csv") == meta["tables"]["annual.csv"]
    a = tab(SOURCE / "annual.csv")
    frame = a[
        (a.费用 == "压力")
        & (a.复投.isin([0, 1]))
        & (a.连续 == 1)
        & (a.仓位上限 == 10000)
        & (a.策略.isin(SPEC["方案"]))
        & (a.参与率.isin(SPEC["参与率"]))
        & (a.退出 == 19)
    ]
    for r in frame.itertuples():
        TRUTH[r.策略, r.参与率, r.复投, r.起点, r.延迟, r.年, r.递补] = (r.起始权益, r.结束权益, r.成交数)
    assert len(TRUTH) == 1440


def one(job, y, o):
    model, fraction, reinvest, phase, delay = job
    begin, final, trades = TRUTH[(*job, y, o)]
    src, series, _ = CACHED[y, o]
    cols = PRIOR["方案"].index(model)
    cfg = [begin, 10000.0, reinvest, 7.5, 2.0, 4.0, fraction, LIMIT[model]]
    depth = ORIGINAL[y, o, delay, fraction][7]
    metrics, net, _, details = run_year(
        src, series[cols], np.arange(len(src.clock)) % 6 == phase, delay, cfg, True, 1, 2, depth
    )
    assert abs(begin + net.sum() - final) < 1e-5 and metrics[10] == trades
    nav, gross, large, checks = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        details,
        PRICES[y, o],
        delay // 60,
        fraction,
        reinvest,
        begin,
        10000.0,
    )
    np.testing.assert_allclose(nav[59::60], begin + net.cumsum(), atol=1.0e-5, rtol=0.0)
    assert np.isfinite(nav).all() and nav.min() > 0
    return nav, gross, large, checks


def extreme(nav, step):
    moved = nav[step:] / nav[:-step] - 1.0
    ix = int(moved.argmin() + step)
    return [moved[ix - step] * 100.0, nav[ix] - nav[ix - step], ix]


def evaluate(job):
    chunks = []
    checks = []
    rows = []
    intervals = []
    for y, o in CASES:
        nav, gross, large, info = one(job, y, o)
        checks.append([*job, y, o, len(nav), *info])
        if y < 2026:
            chunks.append((nav, gross, large))
            continue
        full = [*chunks, (nav, gross, large)]
        curve = np.r_[10000.0, np.concatenate([q[0] for q in full])]
        assert len(curve) == 2093761
        total = np.concatenate([q[1] for q in full])
        peak = np.maximum.accumulate(curve)
        draw = 1.0 - curve / peak
        bottom = int(draw.argmax())
        top = int(curve[: bottom + 1].argmax())
        hourly = curve[::60]
        sparse = 1.0 - hourly / np.maximum.accumulate(hourly)
        assert draw.max() + 1e-12 >= sparse.max()
        active = total > curve[1:] + 1.0e-6
        origin = 1672531200
        worst = extreme(curve, 60)
        widest = max(np.max(q[2] / q[0]) for q in full)
        for length in (1, 5, 15, 60, 360, 1440):
            rate, loss, point = extreme(curve, length)
            intervals.append(
                [*job, o, length, origin + (point - length) * 60, origin + point * 60, loss, rate]
            )
        rows.append(
            [
                *job,
                o,
                curve[-1],
                (curve[-1] - 10000.0) / 34896.0,
                100.0 * sparse.max(),
                100.0 * draw.max(),
                100.0 * (draw.max() - sparse.max()),
                origin + top * 60,
                origin + bottom * 60,
                worst[0],
                worst[1],
                float(np.max(total / curve[1:])),
                int(active.sum()),
                widest,
                curve.min(),
                np.sum(active.reshape(-1, 60).any(1)),
            ]
        )
    return rows, checks, intervals


def main(n):
    start = time.time()
    evidence()
    setup(2023, 0)
    test = one((0, 0.01, 0, 0, 180), 2023, 0)
    print("逐分钟", len(test[0]), test[-1], flush=True)
    if n == 0:
        return
    for y, o in CASES[1:]:
        setup(y, o)
    jobs = [
        (i, f, k, p, d)
        for i in SPEC["方案"]
        for f in SPEC["参与率"]
        for k in (0, 1)
        for p in range(6)
        for d in (180, 600)
    ]
    scores = []
    audits = []
    windows = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(evaluate, j) for j in jobs]):
            summary, checks, observed = future.result()
            scores.extend(summary)
            audits.extend(checks)
            windows.extend(observed)
            if len(audits) % 60 == 0:
                print("累计", len(audits), time.time() - start, flush=True)
    assert len(scores) == 576 and len(audits) == 1440 and len(windows) == 3456
    OUTPUT = "策略 参与率 复投 起点 延迟 "
    records = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, cols, rows in [
        (
            "paths",
            "递补 期末 每小时 整点回撤 分钟回撤 扩大百分点 峰值时间 谷底时间 最差滚动小时比率 最差滚动小时金额 最大敞口比 敞口超权益分钟 最高单币比 最低净值 超额小时",
            scores,
        ),
        ("checks", "年 递补 分钟数 交易笔数 退出笔数 成交偏差 退出偏差 逐时偏差", audits),
        ("weak", "递补 分钟 起始 结束 净收益 收益率", windows),
    ]:
        f = OUT / (fn + ".csv")
        headers = (OUTPUT + cols).split()
        assert all(len(r) == len(headers) for r in rows)
        write_csv(f, headers, sorted(rows))
        records[f.name] = digest(f)
    frozen(
        OUT / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_marks.py")),
            files=records,
            checked=len(audits),
            elapsed=time.time() - start,
        ),
    )
    print(
        "重算",
        len(audits),
        sum(row[7] for row in audits),
        max(row[-1] for row in audits),
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
