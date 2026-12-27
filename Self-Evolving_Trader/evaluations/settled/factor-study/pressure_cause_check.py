from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.position_signals import standardized
from pressure_audit import HOME, CASES, tab
from pressure_inputs import load_data
from pressure_impact import verify, ORIGINAL
from pressure_validation_hold import independent, ARMS
from pressure_liquid_engine import run_year
from pressure_attribution import review
from pressure_close_ledger import detailed
from pressure_deals import COLS

PLAN = HOME / "causes-41.json"
KEY = "1a16e61711d3dfe992264d7f7a6cdf467bf3c348a197d4c36e8fc724e33bf6b9"
DIR = HOME / "causes-41"
STUDY = HOME / "interaction-40"
HISTORY = HOME / "attribution-03"
DATA = {}
BASE = {}
MODEL = (2, 4, 5)


def initialize():
    assert digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    verify()
    annual = tab(STUDY / "annual.csv")
    assert digest(STUDY / "annual.csv") == read(STUDY / "evidence.json")["tables"]["annual.csv"]
    b = annual[(annual.参与率 == 0.01) & (annual.费用 == "压力") & annual.策略.isin(MODEL)]
    for row in b.itertuples():
        k = row.年, row.递补, row.起点, row.延迟, row.复投, row.连续, row.策略
        BASE[k] = row.起始权益, row.结束权益, row.成交数, row.成交支出
    assert len(BASE) == 720
    for y, o in CASES:
        src = load_data(y, o, True)
        vectors, events = independent(src)
        views = vectors[[ARMS.index(v) for v in MODEL]]
        path = HISTORY / f"context-{y}-{o}.npz"
        assert digest(path) == read(HISTORY / "summary.json")["files"][path.name]
        with np.load(path, allow_pickle=False) as packet:
            assert np.array_equal(packet["clock"], src.clock)
            info = packet["state"]
        gap = standardized(info[:, :, 5] - info[:, :, 6])
        DATA[y, o] = src, views, info, gap


def inspect(job):
    y, o, p, lag, wealth, continuity = job
    src, plans, terms, gap = DATA[y, o]
    active = np.arange(len(src.clock)) % 6 == p
    rows = []
    ledgers = []
    ending = []
    cash = []
    for mode, w in zip(MODEL, plans, strict=True):
        initial, final, orders, expense = BASE[(*job, mode)]
        cap = ORIGINAL[y, o, lag, 0.01][7]
        cfg = [initial, 10000.0, wealth, 7.5, 2.0, 4.0, 0.01, 0.02]
        stats, net, _, tape = run_year(src, w, active, lag, cfg, True, 1, 2, cap)
        assert (
            abs(initial + net.sum() - final) < 1.0e-5
            and stats[10] == orders
            and abs(stats[7] - expense) < 1.0e-6
        )
        book = review(src, tape, p, 6, (2.0, 7.5))
        trades = book["exits"]
        decomposition = detailed(src, tape, trades)
        gap_max = np.max(np.abs(trades[:, 11] - decomposition[:, :7].sum(1)), initial=0.0)
        assert gap_max < 1.0e-6 and abs(trades[:, 11].sum() - net.sum()) < 1e-5
        np.testing.assert_allclose(net, book["hourly"][:, 1], atol=1.0e-6, rtol=0.0)
        symbols = src.symbols[src.spans[:, 0]]
        target = DIR / f"book/{y}-{o}/{mode}-{wealth}-{continuity}-{p}-{lag}.npz"
        target.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(target, **book, attribution=decomposition, symbols=symbols, spans=src.spans)
        ledgers.append(
            [
                *job,
                mode,
                str(target.relative_to(DIR)),
                digest(target),
                len(trades),
                int((trades[:, 11] < -1.0e-9).sum()),
                gap_max,
                net.sum(),
                initial,
                final,
            ]
        )
        ending.append(tape)
        cash.append(initial + np.r_[0.0, net.cumsum()[:-1]])
    all_data = np.stack(ending)
    capital = np.stack(cash)
    for a, b in src.spans:
        steps = np.arange(a + p, b, 6)
        raw = plans[0, steps]
        new = plans[1, steps]
        prior = np.vstack((np.zeros_like(new[:1]), new[:-1]))
        flags = (new == 0.0) & (prior * raw > 0.0)
        for r, j in zip(*np.nonzero(flags)):
            t = steps[r]
            name = src.symbols[t, j]
            sign = np.sign(raw[r, j])
            z = sign * gap[t, j]
            assert z < -0.75 and terms[t, j, 4] > 0.05 and t - a >= 6
            later = steps[(steps > t) & (np.sign(raw[:, j]) != sign)]
            stop = int(later[0]) if len(later) else b
            now = src.hour[t, j, 0]
            prev = all_data[:, t - 1, j, 1]
            current = all_data[:, t, j, 1]
            before_diff = abs(prev[0] - prev[1]) * now
            fired = abs(current[0] - current[1]) * now
            clipped = abs(current[1]) * now > 1.0e-7
            ahead = int(src.clock[t])
            outcomes = [("方向结束", stop - t), ("退出再调仓", min(b, stop + 6) - t)]
            for hours in (1, 3, 6, 12, 24):
                if t + hours <= b:
                    outcomes.append((str(hours) + "小时", hours))
            for horizon, length in outcomes:
                end = t + length
                sub = all_data[:, t:end]
                cashflow = sub[:, :, :, 5].sum(axis=(1, 2))
                legs = sub[:, :, j, :]
                direct = legs[:, :, 5].sum(axis=1)
                drag = legs[:, :, 2].sum(axis=1)
                carry = legs[:, :, 3].sum(axis=1)
                reserve = legs[:, -1, 4] - all_data[:, t - 1, j, 4]
                price = direct + drag + carry + reserve
                total = cashflow[1] - cashflow[0]
                matched = cashflow[1] - cashflow[2]
                increment = direct[1] - direct[0]
                alt = direct[1] - direct[2]
                assert (
                    abs(
                        (price[1] - price[0])
                        + (drag[0] - drag[1])
                        + (carry[0] - carry[1])
                        + (reserve[0] - reserve[1])
                        - increment
                    )
                    < 1.0e-6
                )
                old_returns = sign * (src.hour[t:end, j, 1] / now - 1.0)
                remaining = (
                    0.0 if end == b else abs(legs[1, -1, 1] - legs[0, -1, 1]) * src.hour[end - 1, j, 1]
                )
                rows.append(
                    [
                        *job,
                        ahead,
                        name,
                        sign,
                        horizon,
                        length,
                        int(length == b - t),
                        int(stop == b),
                        z,
                        raw[r, j],
                        int(flags[r].sum()),
                        before_diff,
                        fired,
                        int(clipped),
                        prev[0],
                        prev[1],
                        current[0],
                        current[1],
                        current[2],
                        now,
                        *capital[:, t],
                        *direct,
                        increment,
                        alt,
                        total,
                        matched,
                        total - increment,
                        price[1] - price[0],
                        drag[0] - drag[1],
                        carry[0] - carry[1],
                        reserve[0] - reserve[1],
                        remaining,
                        min(0.0, old_returns.min()),
                        max(0.0, old_returns.max()),
                        old_returns[-1],
                        *terms[t, j],
                    ]
                )
    return rows, ledgers


def main(workers):
    start = time.time()
    initialize()
    jobs = sorted(set(k[:-1] for k in BASE))
    assert len(jobs) == 240
    rows = []
    ledgers = []
    first, account = inspect(jobs[0])
    rows.extend(first)
    ledgers.extend(account)
    print("首批", len(rows), len(ledgers), time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(inspect, j) for j in jobs[1:]]):
            first, account = f.result()
            rows.extend(first)
            ledgers.extend(account)
            if len(ledgers) % 60 == 0:
                print(len(ledgers), time.time() - start, flush=True)
    assert len(ledgers) == 720
    titles = (
        "整点 合约 方向 评价 小时 到月末 方向持续至月末 分数 原目标 同次退出数 之前差额 之后差额 出现剩余 原持仓 先前持仓 原计划成交后 退出后 平均收缩后 开盘 原本金 退出本金 分散本金 原净收益 退出净收益 分散净收益 合约差 同额合约差 组合差 同额组合差 其他差额 行情差 执行差 资金费差 准备金差 期末剩余差额 原方向最大逆向 原方向最大顺向 原方向终止变动".split()
        + COLS
    )
    prefix = "年 递补 起点 延迟 复投 连续".split()
    digest_map = {}
    for title, headers, items in [
        ("observations", titles, rows),
        ("summary", "策略 文件 摘要 平仓数 亏损数 分解差 净收益 初始权益 终止权益".split(), ledgers),
    ]:
        f = DIR / (title + ".csv")
        assert all(len(r) == len(prefix) + len(headers) for r in items)
        write_csv(f, prefix + headers, sorted(items))
        digest_map[f.name] = digest(f)
    frozen(
        DIR / "proof.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            files=digest_map,
            books=len(ledgers),
            records=len(rows),
            elapsed=time.time() - start,
        ),
    )
    print(
        "总计",
        len(rows),
        len(ledgers),
        sum(k[9] for k in ledgers),
        sum(k[10] for k in ledgers),
        max(k[11] for k in ledgers),
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
