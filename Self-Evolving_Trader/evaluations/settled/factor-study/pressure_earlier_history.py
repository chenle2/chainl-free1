from __future__ import annotations
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from types import SimpleNamespace
from pathlib import Path
import sys
import time
import numpy as np
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.position_signals import load
from sim.rate_fit import month_edges
from sim.entry_filter import PositionInputs, FlowHistory, candidate, select_month
from holding_filter import expansion_rule, reconsider, InterestHistory
from pressure_audit import tab
from pressure_prior_spot import TARGET, check, KEY, PLAN
from pressure_supplement import ALIAS, location, decode
from cash_replay_2022 import verify, market
from normalized_2022 import prices, settlement, START, END, SYMBOL, EVENT
from minute_cash_2022 import delivery
from plan_2022 import DB
from pressure_shared_funds import blend
from pressure_liquid_engine import run_year, FailedFill
from pressure_attribution import review
from pressure_close_ledger import detailed

SPEC = read(PLAN)["design"]
CUT = EVENT // 3600 * 3600
SPOT = {}
FEEDS = {}
BANK = {}
TRIAL = {}
SCHEDULE = {
    0: (6, 0.005),
    2: (6, 0.02),
    26: (6, 0.01),
    27: (6, 0.02),
    36: (2, 0.01),
    47: (6, 0.02),
    56: (2, 0.01),
}


def load_spot():
    stamp = read(TARGET / "spot.json")
    assert stamp["source"] == digest(Path(__file__).with_name("pressure_prior_spot.py"))
    assert stamp["table"] == digest(TARGET / "spot.csv") and stamp["plan"] == KEY
    assert digest(TARGET / "exclusions.csv") == stamp["exclusions"]
    for r in tab(TARGET / "spot.csv").itertuples():
        token = r.现货, r.月份
        if r.核验 == "缺档":
            SPOT[token] = np.empty((0, 9))
            continue
        if r.核验 == "过滤短时段":
            path = TARGET / f"clean-{token[0]}-{token[1]}.npy"
            assert digest(path) == r.摘要
            SPOT[token] = np.load(path, allow_pickle=False)
            continue
        assert r.核验 == "核验通过"
        path = location("spot", *token)
        assert digest(path) == r.摘要
        SPOT[token] = decode(path.read_bytes(), "spot", r.月份)
        assert len(SPOT[token]) == r.行数


def monthly_volume(panel, size):
    times = panel.time[790 : 958 + size]
    vol = np.full((len(times), 20, 2), np.nan)
    keys = sorted({utc(int(t))[:7] for t in times})
    for c, sym in enumerate(panel.symbols):
        code = ALIAS.get(sym, sym)
        total = np.vstack([SPOT[code, m] for m in keys])
        aligned = total[(total[:, 0] >= times[0]) & (total[:, 0] <= times[-1])]
        ids = np.searchsorted(times, aligned[:, 0])
        assert np.array_equal(times[ids], aligned[:, 0]) and len(set(ids)) == len(ids)
        closing = aligned[:, 4] * (1.0 if code == sym else 1000.0)
        ok = (abs(np.log(closing / panel.close[790 + ids, c])) <= 0.5) & (aligned[:, 6] > 0.0)
        vol[ids[ok], c] = aligned[ok][:, [6, 8]]
    return vol


def signals(view, values, masked, underlying, spot):
    p = view.panel
    times = values["clock"]
    L = len(times)
    qty = underlying.copy()
    if masked:
        qty[:] = np.nan
    feed = qty[958:-2]
    terms = values["targets"][:, 3 if masked else 0]
    inputs = PositionInputs(
        times, terms, p.time[:-2], p.close[:-2], view.live[:-2], feed[:, :, 3], feed[:, :, 2], feed[:, :, 4]
    )
    volumes = FlowHistory(p.time[790:-2], p.volume[790:-2], p.buy[790:-2], spot[:, :, 0], spot[:, :, 1])
    current = select_month(inputs, volumes, candidate())
    hist = InterestHistory(p.time[934:-2], qty[934:-2, :, 0])
    ongoing = reconsider(times, current, hist, replace(expansion_rule(), selection="persistent"))
    demand = reconsider(times, current, hist, expansion_rule())
    if masked:
        assert not current.position_warning.any() and not demand.excluded.any() and not ongoing.excluded.any()
    result = {
        0: terms,
        2: current.targets,
        26: ongoing.targets,
        27: ongoing.targets,
        36: ongoing.targets,
        47: demand.targets,
        56: demand.targets,
    }
    summaries = []
    for name, w in result.items():
        assert w.shape == (L, 20)
        step, _ = SCHEDULE[name]
        v = blend(w, [(0, L)], step)
        for t in (0, 1, L // 2, L - 1):
            positions = [w[t - h] for h in range(0, 6, step) if h <= t]
            np.testing.assert_allclose(v[t], np.sum(positions, axis=0) * step / 6.0, atol=1.0e-12, rtol=0.0)
        result[name] = v
    valid = np.isfinite(feed).all(2) & view.live[958:-2]
    summaries.append(
        [
            utc(times[0])[:7],
            masked,
            L,
            int(view.live[958:-2].sum()),
            int(valid.sum()),
            int((valid.sum(1) >= 16).sum()),
            int(np.isfinite(spot[168:, :, 0]).sum()),
            int(np.sum(current.first & current.blocked)),
            int(ongoing.triggered.sum()),
            int(demand.triggered.sum()),
        ]
    )
    return result, summaries


def frame(view):
    panel = view.panel
    tick = np.broadcast_to(panel.ticks, panel.close.shape)
    return np.stack(
        [
            panel.open[960:],
            panel.close[960:],
            panel.funding[960:],
            view.volume[958:-2],
            tick[960:],
            view.live[960:],
            panel.close[959:-1],
        ],
        axis=2,
    )


def resources(view, start, length):
    p = view.panel
    label = utc(start)[:7]
    raw = prices(label)
    minute = np.zeros((length, 20, 25, 5))
    minute[:, :, :, 0] = 1.0
    final = np.zeros((20, 42, 2, 2))
    for j, name in enumerate(p.symbols):
        values = raw.markets[name]
        assert values.opening == start
        n = int(view.live[960:, j].sum())
        assert n <= length and view.live[960 : 960 + n, j].all()
        if n < length:
            assert name == SYMBOL and start + n * 3600 == CUT
        assert len(values.bars) >= n * 60
        cols = minute[:n, j]
        cols[:, :, 0] = values.bars[: n * 60, 0].reshape(n, 60)[:, :25]
        cols[:, :, 1:3] = values.quantity[: n * 60].reshape(n, 60, 2)[:, :25]
        cols[:, :, 3:5] = values.value[: n * 60].reshape(n, 60, 2)[:, :25]
        if n == length:
            assert len(values.bars) == 60 * n
            final[j, :, :, 0] = values.quantity[-42:]
            final[j, :, :, 1] = values.value[-42:]
    return minute, final


def depth(src, delay, rate):
    cap = np.zeros((8760, 20, 2))
    width = delay // 60
    for i, (a, b) in enumerate(src.spans):
        tick = src.lot[i, 0]
        values = src.minute[b - 337 : b - 2, :, width : width + 15, 1:3]
        amount = np.floor(values * rate / tick[None, :, None, None] + 1.0e-9) * tick[None, :, None, None]
        totals = amount.sum(2)
        past = np.lib.stride_tricks.sliding_window_view(totals, 168, axis=0)
        assert past.shape == (168, 20, 2, 168)
        cap[b - 168 : b] = np.quantile(past, 0.25, axis=-1)
    return cap


def prepare():
    check()
    verify()
    load_spot()
    timeline = np.arange(START, END, 3600)
    n = len(timeline)
    assert n == 8760
    labels = np.empty((n, 20), dtype="U40")
    minutes = np.empty((n, 20, 25, 5))
    terminal = np.empty((12, 20, 42, 2, 2))
    units = np.empty((12, 3, 20))
    periods = np.empty((12, 2), dtype=np.int64)
    bounds = settlement()
    snapshots = {price: [] for price in bounds}
    coverage = []
    signals_all = {(k, v): [] for k in (0, 1) for v in SPEC["编号"]}
    for i, (first, last) in enumerate(month_edges(START, END)):
        original, props, _ = market(first, last)
        p = original.panel
        left = (first - START) // 3600
        right = (last - START) // 3600
        periods[i] = [left, right]
        np.testing.assert_array_equal(props["clock"], timeline[left:right])
        labels[left:right] = np.array(p.symbols)
        units[i] = np.stack([original.step, original.minimum, original.min_amount])
        spot = monthly_volume(p, right - left)
        raw = load(DB, p).entries
        for mask in (0, 1):
            out, pieces = signals(original, props, mask, raw, spot)
            coverage.extend(pieces)
            for identity, values in out.items():
                signals_all[mask, identity].append(values)
        trade = delivery(original, bounds[0])
        minutes[left:right], terminal[i] = resources(trade, first, right - left)
        for price in bounds:
            snapshots[price].append(frame(delivery(original, price)))
        print(utc(first), coverage[-2], flush=True)
    assert np.isfinite(minutes).all() and np.isfinite(terminal).all()
    for price, pieces in snapshots.items():
        arr = np.vstack(pieces)
        assert arr.shape == (8760, 20, 7) and np.isfinite(arr).all()
        assert np.all(arr[(timeline >= CUT) & (timeline < 1654041600), :, 5].sum(1) == 19)
        FEEDS[price] = SimpleNamespace(
            lot=units, spans=periods, minute=minutes, exit=terminal, clock=timeline, symbols=labels, hour=arr
        )
    for name, parts in signals_all.items():
        TRIAL[name] = np.vstack(parts)
    for delay in (180, 600):
        for share in SPEC["参与率"]:
            BANK[delay, share] = depth(FEEDS[bounds[0]], delay, share)
    return coverage, bounds


def measure(job):
    method, phase, lag, flag, mask, tier, share, exit_price = job
    data = FEEDS[exit_price]
    step, limit = SCHEDULE[method]
    commission, slippage = SPEC["成本"][tier]
    params = [10000.0, 10000.0, flag, commission, slippage, 4.0, share, limit]
    weights = TRIAL[mask, method]
    phase_mask = np.arange(8760) % step == phase
    cap = BANK[lag, share]
    capture = tier == 0 and share == 0.01 and exit_price == min(FEEDS)
    try:
        stats, curve, contrib, tape = run_year(data, weights, phase_mask, lag, params, capture, 1, 2, cap)
    except FailedFill as exc:
        return None, None, None, None, [*job, str(exc)]
    nav = 10000.0 + np.r_[0.0, curve.cumsum()]
    day = curve.reshape(-1, 24).sum(1)
    summary = [
        *job,
        *stats[:16],
        100.0 * np.min(curve / nav[:-1]),
        100.0 * np.min(day / nav[:-1:24]),
        10000.0 * np.log1p(curve / nav[:-1]).mean(),
        contrib.get(SYMBOL, 0.0),
    ]
    months = []
    for a, b in data.spans:
        months.append(
            [
                *job,
                utc(data.clock[a])[:7],
                b - a,
                nav[a],
                nav[b],
                curve[a:b].sum(),
                curve[a:b].mean(),
                curve[a:b].min(),
            ]
        )
    audit = None
    if capture:
        book = review(data, tape, phase, step, (slippage, commission))
        trades = book["exits"]
        attribution = detailed(data, tape, trades)
        np.testing.assert_allclose(curve, book["hourly"][:, 1], rtol=0.0, atol=1.0e-6)
        expiry = (CUT - START) // 3600
        col = list(data.symbols[expiry]).index(SYMBOL)
        passage = int(data.spans[4, 1])
        assert (np.abs(tape[expiry:passage, col, 1]) <= 1.0e-10).all()
        assert data.hour[expiry, col, 0] == exit_price
        f = TARGET / "books" / ("-".join(map(str, job[:5])) + ".npz")
        np.savez_compressed(
            f, **book, symbols=data.symbols[data.spans[:, 0]], spans=data.spans, attribution=attribution
        )
        audit = [
            *job,
            str(f.relative_to(TARGET)),
            digest(f),
            len(trades),
            int((trades[:, 11] < -1.0e-9).sum()),
            abs(trades[:, 11].sum() - curve.sum()),
            tape[expiry - 1, col, 1],
            tape[expiry, col, 2],
        ]
    return summary, months, audit, day, None


def match_baseline():
    earlier = tab(TARGET.parent.parent / "stress-2022" / "paths/annual.csv")
    sample = earlier[
        (earlier.情景 == "pressure")
        & (earlier.启动 < 6)
        & (earlier.方案.isin(["regime-half", "base-relative"]))
    ]
    assert len(sample) > 10
    rows = []
    for x in sample.itertuples():
        price = min(FEEDS, key=lambda v: abs(v - x.结算价))
        assert abs(price - x.结算价) < 1.0e-10
        mask = 0 if x.方案 == "regime-half" else 1
        original = TRIAL[mask, 0]
        stats, net, _, _ = run_year(
            FEEDS[price],
            original,
            np.arange(8760) % 6 == x.启动,
            x.延迟,
            [10000.0, 10000.0, 0, 7.5, 2.0, 4.0, 0.05, 0.005],
            False,
            0,
            2,
            BANK[x.延迟, 0.05],
        )
        difference = net.sum() - x.净收益
        rows.append(
            [
                x.方案,
                x.启动,
                x.延迟,
                price,
                difference,
                stats[7] - x.交易成本,
                stats[8] - x.资金费净支出,
                stats[10] - x.成交数,
            ]
        )
    return rows


def main(n):
    start = time.time()
    coverage, prices_table = prepare()
    control = match_baseline()
    print(
        "旧口径核对", len(control), np.max(abs(np.asarray(control)[:, 4:].astype(float)), axis=0), flush=True
    )
    assert np.max(abs(np.asarray(control)[:, 4:].astype(float))) < 1.0e-5
    jobs = [
        (m, p, d, g, r, k, z, v)
        for m in SPEC["编号"]
        for p in range(SCHEDULE[m][0])
        for d in (180, 600)
        for g in (0, 1)
        for r in (0, 1)
        for k in (0, 1)
        for z in SPEC["参与率"]
        for v in prices_table
    ]
    (TARGET / "books").mkdir(exist_ok=True, parents=True)
    probe = (36, 0, 180, 0, 0, 0, 0.01, prices_table[0])
    result = {probe: measure(probe)}
    print("执行核对", len(jobs), time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(measure, j): j for j in jobs if j != probe}
        for task in as_completed(tasks):
            result[tasks[task]] = task.result()
            if len(result) % 500 == 0:
                print(len(result), time.time() - start, flush=True)
    valid = [result[j] for j in jobs if result[j][-1] is None]
    annual = [q[0] for q in valid]
    monthly = [v for group in valid for v in group[1]]
    books = [x[2] for x in valid if x[2] is not None]
    misses = [result[j][-1] for j in jobs if result[j][-1] is not None]
    days = np.stack([x[3] for x in valid])
    assert len(annual) + len(misses) == len(jobs) and days.shape == (len(annual), 365)
    title = "版本 起点 延迟 复投 关持仓 高成本 参与率 终止价 "
    files = {}
    for label, columns, rows in [
        (
            "annual",
            title
            + "小时 净收益 每小时 最大回撤 最差小时 最差日 成交额 交易成本 资金费 平均持仓 成交数 未完整成交 未成交 未完成额 持仓权益比 超额小时 最差小时百分比 最差日百分比 增长基点 LUNA",
            annual,
        ),
        ("monthly", title + "月份 小时 期初 期末 净收益 每小时 最差小时", monthly),
        ("invalid", title + "原因", misses),
        ("check", "方案 起点 延迟 终止价 净额差 费用差 资金费差 订单差", control),
        ("books", title + "文件 摘要 平仓 亏损 分解差 终止前持仓 终止费用", books),
        (
            "coverage",
            "月份 关持仓 小时 合约小时 具备持仓小时 覆盖十六合约时数 现货小时 忽略开仓 连续冲突退出 反向增仓退出",
            coverage,
        ),
    ]:
        assert all(len(row) == len(columns.split()) for row in rows), label
        file = TARGET / (label + ".csv")
        write_csv(file, columns.split(), rows)
        files[file.name] = digest(file)
    daily = TARGET / "daily.npz"
    np.savez_compressed(daily, days=days)
    files[daily.name] = digest(daily)
    frozen(
        TARGET / "proof.json",
        dict(
            program=digest(Path(__file__)),
            schema=KEY,
            marks=prices_table,
            spot=digest(TARGET / "spot.json"),
            valid=len(valid),
            maximum=len(jobs),
            failed=len(misses),
            books=len(books),
            receipts=files,
            seconds=time.time() - start,
        ),
    )
    print(
        "总计",
        len(valid),
        len(misses),
        len(books),
        sum(r[10] for r in books),
        sum(r[11] for r in books),
        time.time() - start,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
