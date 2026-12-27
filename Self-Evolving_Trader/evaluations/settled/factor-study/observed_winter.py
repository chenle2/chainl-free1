from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import math
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges
from cash_replay_2022 import config, calendar, delivery, settlement, START, END, SPLIT, HOME, verify
from normalized_2022 import prices
from reserved_factors import Windowed
from loss_engine import tracked
from matched_fills import Shortfall

POLICY = "2d15dcd9e67cff838555ff0847f20cd84fb5daadcbd6ad56bb46d2778b714b33"
DESIGN = HOME.parent / "observed-turns-2022.json"
TARGET = HOME / "complete-signal"
SIZE = {"regime-half": 2500, "relative-ratio-buffer": 5000}
LABELS = ("月初等待", "缺少完整信号", "具备完整信号")
COLS = "情景 延迟 启动 策略 资金上限"


def check():
    assert digest(DESIGN) == POLICY and all(digest(Path(k)) == v for k, v in read(DESIGN)["sources"].items())
    return verify()


def sample_block(first, last, view, planned, params, delay):
    warm = first - 960 * 3600
    original = view.panel
    lo = int(original.time.searchsorted(warm))
    hi = int(original.time.searchsorted(last))
    active = slice(lo, hi)
    piece = replace(view, panel=original.cut(warm, last), volume=view.volume[active], live=view.live[active])
    assert len(piece.panel.time) == 966 and piece.panel.time[960] == first
    signal = planned[active]
    times = np.arange(6) == 0
    assert np.isfinite(signal[958]).all()
    engine = Windowed(delay, params["scenario"]["costs"], prices)
    engine.ends = {utc(first)[:7]: last}
    ledger, moves, legs, held, net = tracked(piece, params, first, last, signal, times, engine, 0, 10000.0)
    gain = math.fsum(row[1] for row in ledger)
    assert len(ledger) == 6 and abs(gain - net.sum()) < 1e-6 and abs(gain - math.fsum(legs.values())) < 1e-6
    fees = math.fsum(q[4] for q in moves)
    paid = math.fsum(row[5] for row in ledger)
    amount = math.fsum(abs(q[2] * q[3]) for q in moves)
    capital = np.r_[10000.0, [r[2] for r in ledger]]
    assert len(engine.records) == len(moves) and engine.tally["estimated"] == 0
    m = (1.0 - capital / np.maximum.accumulate(capital)).max() * 100.0
    positions = int(np.sum(abs(held[0]) > 1.0e-8))
    return [
        gain,
        gain + fees + paid,
        fees,
        paid,
        m,
        amount,
        len(moves),
        positions,
        engine.tally["expired"],
        engine.tally["部分"],
        engine.tally["未成交"],
    ]


def collect(job):
    phase, tier, delay = job
    lists = {uid: calendar(uid, phase) for uid in SIZE}
    priceset = settlement()
    sectors = []
    intervals = []
    samples = []
    errors = []
    for j, (a, b) in enumerate(month_edges(START, END)):
        opened = lists["relative-ratio-buffer"][j][4]
        scheduled = np.arange(phase, len(opened), 6)
        starts = np.flatnonzero(opened)
        assert all((starts - phase) % 6 == 0)
        groups = np.zeros(len(opened), dtype=np.int8)
        for k in scheduled:
            groups[k : k + 6] = 2 if opened[k] else 1
        sectors.append(groups)
        for uid, budget in SIZE.items():
            params = dict(config(uid, tier), capital=budget)
            lo, hi, view, signal, live, absent = lists[uid][j]
            assert lo == a and hi == b and live.shape == opened.shape and np.all(live[starts])
            time_view = delivery(view, priceset[0])
            prefix = [tier, delay, phase, uid, budget]
            intervals.append((uid, a, b, time_view, signal, live, groups))
            for k in starts:
                left = int(a + k * 3600)
                if left + 21600 > b:
                    continue
                try:
                    earn = sample_block(left, left + 21600, time_view, signal, params, delay)
                except Shortfall as ex:
                    errors.append([*prefix, utc(left), str(ex)])
                    continue
                samples.append([*prefix, utc(left), *earn])
    actual = []
    annual = []
    for uid, budget in SIZE.items():
        params = dict(config(uid, tier), capital=budget)
        money = 10000.0
        pieces = []
        for key, a, b, v, signal, active, groups in intervals:
            if key != uid:
                continue
            fill = Windowed(delay, params["scenario"]["costs"], prices)
            fill.ends = {utc(a)[:7]: b}
            ledger, moves, _legs, _held, _coin = tracked(v, params, a, b, signal, active, fill, phase, money)
            money = ledger[-1][2]
            fees = np.zeros(len(ledger))
            paid = np.array([r[5] for r in ledger])
            exposure = np.array([r[3] for r in ledger])
            totals = np.array([r[1] for r in ledger])
            at = {r[0]: j for j, r in enumerate(ledger)}
            at[utc(b - 1)] = len(ledger) - 1
            for step in moves:
                fees[at[step[0]]] += step[4]
            pieces.append(np.column_stack((totals, fees, paid, exposure)))
        path = np.vstack(pieces)
        types = np.concatenate(sectors)
        assert (
            path.shape == (8760, 4)
            and types.shape == (8760,)
            and abs(path[:, 0].sum() + 10000 - money) < 1.0e-6
        )
        meta = [tier, delay, phase, uid, budget]
        annual.append((meta, path[:, 0]))
        for i, name in enumerate(LABELS):
            f = path[types == i]
            actual.append(
                [
                    *meta,
                    name,
                    len(f),
                    float(f[:, 0].sum()),
                    float(f[:, 1].sum()),
                    float(f[:, 2].sum()),
                    float(f[:, 3].sum()),
                    int((f[:, 3] > 1.0e-6).sum()),
                ]
            )
    return actual, samples, errors, annual


def main(n, scope):
    manifest = check()
    assert 1 <= n <= 5 and scope in ("test", "full")
    dates = [(offset, tier, lag) for offset in range(6) for tier, lags in SPLIT.items() for lag in lags]
    if scope == "test":
        result = collect(dates[0])
        print([len(v) for v in result])
        return
    TARGET.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        jobs = list(pool.map(collect, dates))
    hours, cases, missing, yearly = [[item for q in jobs for item in q[i]] for i in range(4)]
    assert len(hours) == 180 and len(yearly) == 60
    files = {}
    ids = []
    raw = []
    for signature, curve in yearly:
        ids.append(signature)
        raw.append(curve)
    for name, cols, rows in (
        ("hours", "类别 小时 净收益 交易成本 资金费净支出 持仓总和 有仓小时", hours),
        (
            "independent",
            "开始时间 净收益 费用前收益 交易成本 资金费净支出 最大回撤 成交额 成交笔数 首批持仓 终止头寸 部分 未成交",
            cases,
        ),
        ("issues", "开始时间 原因", missing),
        ("index", "", ids),
    ):
        path = TARGET / (name + ".csv")
        header = (COLS + " " + cols).split()
        assert all(len(r) == len(header) for r in rows)
        write_csv(path, header, rows)
        files[path.name] = digest(path)
    file = TARGET / "hourly.npz"
    if not file.exists():
        np.savez_compressed(file, net=np.stack(raw))
    else:
        with np.load(file, allow_pickle=False) as prior:
            np.testing.assert_allclose(prior["net"], np.stack(raw), atol=1.0e-9, rtol=0.0)
    files[file.name] = digest(file)
    frozen(
        TARGET / "proof.json",
        dict(
            plan=POLICY,
            strategy=manifest,
            code=digest(Path(__file__)),
            files=files,
            series=len(yearly),
            independent=len(cases),
            missing=len(missing),
        ),
    )
    print(len(hours), len(cases), len(missing))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
