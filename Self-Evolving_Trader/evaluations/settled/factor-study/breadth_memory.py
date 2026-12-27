from __future__ import annotations
import sys
import math
import gc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv, estimate
from shared_ledger import (
    base,
    prior,
    Captured,
    history,
    prices,
    SPLIT,
    KEEP,
    REG,
    CASES,
    ROOT,
    config,
    Shortfall,
    month_table,
)
from breadth_segment import path, action

KEY = "6f4c3bc4336fb600f86c7a5c90d6c6e1358ee9c08af39fbde6148a6153e5a876"
CERT = ROOT / "breadth-memory.json"
DIR = ROOT / "breadth-memory"
DESIGN = read(CERT)["design"]
PREFIX = "年 递补 费用 启动 延迟"
LABELS = "小时 净收益 每小时 回撤 最差日 最差小时 交易总成本 资金费支出 成交数 部分成交 未成交 调仓候选 显示净空 实际干预 干预名义额 干预账户成交笔数 调整总额 平均持仓"
HOUR = 3600


def check():
    data = read(CERT)
    assert digest(CERT) == KEY and all(digest(Path(f)) == h for f, h in data["sources"].items())
    assert (
        data["issued_ms"] < DESIGN["cutoff"] * 1000
        and DESIGN["window"] == 12
        and DESIGN["minimum"] == 4
        and len(DESIGN["arms"]) == 7
    )


def identify(view, active):
    p = view.panel
    assert len(p.symbols) == 20
    items = {}
    counts = Counter()
    for opening in np.flatnonzero(active):
        k = int(opening) + 1
        counts["调仓"] += 1
        if k + 5 > len(active):
            counts["末端"] += 1
            continue
        i = k + 960
        cut = i - 2
        assert p.time[cut] + 7200 == p.time[i] and not active[k : k + 5].any()
        rows = slice(cut - 5, cut + 1)
        volume = p.volume[rows]
        bought = p.buy[rows]
        close = p.close[cut - 3 : cut + 1]
        if not (
            view.live[rows].all()
            and np.isfinite(close).all()
            and (close > 0).all()
            and (volume > 0).all()
            and (bought >= 0).all()
            and (bought <= volume * (1 + 1.0e-9)).all()
        ):
            counts["缺失"] += 1
            continue
        up = (np.diff(close, axis=0) > 0).sum(1)
        bid = int((2 * bought.sum(0) > volume.sum(0)).sum())
        if up.min() >= 14:
            counts["上涨"] += 1
            if bid >= 11:
                counts["同时"] += 1
                items[k] = [int(m) for m in up] + [bid]
    return items, counts


def broker_for(lag, model, quotes, months):
    b = Captured(lag, model["scenario"]["costs"], quotes)
    b.ends = {utc(begin)[:7]: end for begin, end, *_ in months}
    return b


def advisory(history, stamp):
    eligible = [x for x in history if x[0] + 5 * HOUR <= stamp - HOUR and x[1]][-12:]
    assert all((a[0] + 6 * HOUR <= b[0]) for a, b in zip(eligible, eligible[1:]))
    if not eligible:
        return 0, 0, None, None, None, None, None
    stats = []
    for col in [2, 3]:
        diffs = [r[col] for r in eligible]
        stats.extend([math.fsum(diffs) / len(diffs), median(diffs)])
    pass_rule = len(eligible) >= 4 and min(stats) > 1.0e-7
    return len(eligible), int(pass_rule), eligible[-1][0] + 5 * HOUR, *stats


def new_event(sequence, targets, month, model, lag, quotes, original, k, breadth):
    lo, hi, v, weights, active = month
    p = v.panel
    t = int(p.time[960 + k])
    base_rows, _, _, holdings, _, _, _ = original
    initial = holdings[k - 1]
    signal = advisory(sequence, t)
    wanted, ok = action(v, 960 + k, initial, 1)
    if not ok:
        return None
    assert np.all((wanted * initial) >= -1.0e-8)
    targets[k] = int(signal[1])
    estimate_at = 960 + k - 1
    volume = v.volume[estimate_at - 2]
    close = p.close[estimate_at]
    tick = np.broadcast_to(p.ticks, p.open.shape)[estimate_at]
    reserve = estimate(abs(initial) * close, close, volume, tick, model["scenario"]["costs"])
    assert abs(reserve.sum() - base_rows[k - 1][6]) < 1e-6
    balance = base_rows[k - 1][2]
    relative = []
    completed = []
    summaries = []
    for variant in range(5):
        book = broker_for(lag, model, quotes, [month])
        book.steps = dict(zip(p.symbols, v.step, strict=True))
        part = path(
            v,
            model,
            lo,
            hi,
            weights,
            active,
            book,
            balance,
            k,
            k + 5,
            initial,
            reserve,
            {} if variant == 0 else {k: variant},
        )
        entries, transactions, _, _, _, _, amend = part
        if variant == 0:
            np.testing.assert_allclose(
                np.array([r[1:] for r in entries]),
                np.array([r[1:] for r in base_rows[k : k + 5]]),
                atol=1.0e-6,
                rtol=0,
            )
        else:
            assert len(amend) == 1 and amend[0][0:3] == (t, variant, 1)
        amount = 0 if not amend else amend[0][5]
        completed.append(amount)
        net = np.array([r[1] for r in entries]).cumsum()
        fees = math.fsum(r[4] for r in transactions)
        cash = math.fsum(r[5] for r in entries)
        relative.append(net[-1])
        summaries.extend([net[0], net[2], net[4], amount, fees, cash])
    delta = relative[1] - relative[0]
    spread = relative[1] - relative[3]
    comparable = min(completed[1], completed[3]) > 1e-8 and abs(completed[3] / completed[1] - 1) <= 0.01
    sequence.append((t, int(comparable), delta, spread))
    return [t, *breadth, int(comparable), delta, spread, *signal, *summaries]


def full(schedule, model, lag, quotes, variant, plans, tests):
    equity = 10000.0
    fees = 0.0
    turnover = 0.0
    count = 0
    track = []
    changes = []
    broker = broker_for(lag, model, quotes, schedule)
    proof = []
    for month, answers in zip(schedule, plans, strict=True):
        lo, hi, v, weights, active = month
        zero = np.zeros(len(v.panel.symbols))
        actions = {}
        if variant in (1, 2, 3, 4):
            actions = {k: variant for k in tests[lo][0]}
        elif variant in (5, 6):
            actions = {k: (1 if variant == 5 else 3) for k, use in answers.items() if use}
        report = path(v, model, lo, hi, weights, active, broker, equity, 0, len(active), zero, zero, actions)
        rows, trades, _, _, _, _, adjustments = report
        equity = rows[-1][2]
        fees += math.fsum(r[4] for r in trades)
        turnover += math.fsum(abs(r[2] * r[3]) for r in trades)
        count += len(trades)
        track.extend(rows)
        changes.extend(adjustments)
        if variant == 0:
            proof.append(report)
    gains = np.array([r[1] for r in track])
    wealth = 10000 + np.r_[0.0, gains.cumsum()]
    assert abs(equity - wealth[-1]) < 1.0e-6 and count == len(broker.records)
    worst = 100 * (1 - wealth / np.maximum.accumulate(wealth)).max()
    funded = math.fsum(r[5] for r in track)
    completed = [r for r in changes if r[2] and not r[3] and r[5] > 1.0e-8]
    info = [
        len(track),
        gains.sum(),
        gains.mean(),
        worst,
        gains.reshape(-1, 24).sum(1).min(),
        gains.min(),
        fees,
        funded,
        count,
        broker.tally["部分"],
        broker.tally["未成交"],
        len(changes),
        sum(r[2] for r in changes),
        len(completed),
        math.fsum(r[5] for r in completed),
        sum(r[6] for r in completed),
        turnover,
        math.fsum(r[3] for r in track) / len(track),
    ]
    return info, gains, changes, proof


def compute(task):
    year, omit, tier, pilot = task
    expected = prior(year, omit, tier)
    source = history(year, omit, tier, (REG, KEEP)) if year != 2022 else None
    quote = prices if year == 2022 else source.quotes
    model = dict(config(REG, tier), capital=2500)
    assert model["lag_hours"] == 1 and not model.get("reinvest")
    summary = []
    tickets = []
    observations = []
    levels = []
    testsizes = []
    missing = []
    verify = []
    for phase in range(6):
        months = base(source, REG, phase)
        tests = {lo: identify(v, active) for lo, hi, v, decision, active in months}
        counts = sum((val[1] for val in tests.values()), Counter())
        testsizes.append([year, omit, tier, phase, *[counts[k] for k in "调仓 末端 缺失 上涨 同时".split()]])
        for lag in SPLIT[tier]:
            tag = [year, omit, tier, phase, lag]
            memory = []
            answers = [{} for _ in months]
            for variant in range(7):
                try:
                    info, gain, changes, periods = full(months, model, lag, quote, variant, answers, tests)
                    if variant == 0:
                        ref, fees, num = expected[7, phase, lag]
                        np.testing.assert_allclose(gain, ref, atol=1.0e-6, rtol=0)
                        assert abs(info[6] - fees) < 1.0e-6 and info[8] == num
                        verify.append([*tag, float(abs(gain - ref).max()), abs(info[6] - fees), num])
                        for month, report, wishes in zip(months, periods, answers, strict=True):
                            for k, indicators in tests[month[0]][0].items():
                                event = new_event(
                                    memory, wishes, month, model, lag, quote, report, k, indicators
                                )
                                if event is not None:
                                    observations.append([*tag, *event])
                    tickets.extend([*tag, variant, *item] for item in changes)
                    summary.append([*tag, variant, *info])
                    levels.append(gain)
                except Shortfall as failure:
                    missing.append([*tag, variant, str(failure)])
                    if variant == 0:
                        raise
            if pilot:
                return year, phase, len(summary), len(observations), len(missing), counts
        print(year, omit, tier, phase, len(summary), len(observations), len(missing), flush=True)
    folder = DIR / f"{tier}-{year}-{omit}"
    folder.mkdir(exist_ok=True, parents=True)
    proof = {}
    extra = " ".join(
        "动作" + str(k) + measure
        for k in range(5)
        for measure in ["首小时", "三小时", "五小时", "金额", "成本", "资金费"]
    )
    for file, labels, values in [
        ("control", PREFIX + " 最大差异 成本差异 原成交笔数", verify),
        ("results", PREFIX + " 版本 " + LABELS, summary),
        ("coverage", "年 递补 费用 启动 调仓 末端 缺失 上涨 同时", testsizes),
        (
            "events",
            PREFIX
            + " 时间 上涨一 上涨二 上涨三 买方 可比 净差 相对分散 既往数 通过 最近到期 相对维持平均 相对维持中位 相对分散平均 相对分散中位 "
            + extra,
            observations,
        ),
        ("orders", PREFIX + " 版本 时间 实际动作 方向符合 风控覆盖 计划额 实际额 笔数", tickets),
        ("failures", PREFIX + " 版本 异常", missing),
    ]:
        filename = folder / (file + ".csv")
        assert all(len(z) == len(labels.split()) for z in values)
        write_csv(filename, labels.split(), values)
        proof[filename.name] = digest(filename)
    assert len(summary) + len(missing) == 6 * len(SPLIT[tier]) * 7
    dest = folder / "hours.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            np.testing.assert_allclose(data["net"], np.stack(levels), atol=1.0e-7, rtol=0)
    else:
        np.savez_compressed(dest, net=np.stack(levels))
    proof[dest.name] = digest(dest)
    frozen(
        folder / "receipt.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            part=digest(Path(__file__).with_name("breadth_segment.py")),
            files=proof,
            trials=len(summary),
            failed=len(missing),
        ),
    )
    quote.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return year, omit, tier, len(summary), len(observations), len(missing)


def run(n, step):
    check()
    assert 1 <= n <= 6 and step in ("pilot", "all")
    if step == "pilot":
        for t in ((2023, 0, "regular", True), (2022, 0, "pressure", True)):
            print(compute(t), flush=True)
        return
    tasks = [(y, o, tier, False) for y, o in [*CASES, (2022, 0)] for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(compute, tasks))
    print(sum(t[3] for t in result), sum(t[4] for t in result), sum(t[5] for t in result))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
