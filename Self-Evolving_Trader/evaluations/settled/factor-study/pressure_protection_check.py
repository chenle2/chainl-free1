from __future__ import annotations
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import math
import numpy as np
from numba import njit
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_advance import prepare, CACHED, ORIGINAL, DIR, BOOK, CHECK
from pressure_shock_engine import simulate
from pressure_engine import allowance

DEST = HOME / "protection-validation"


@njit(cache=True)
def estimate(units, mark, turnover, tick):
    face = abs(units) * mark
    return face * (
        0.00095 + 0.0002 * math.sqrt(face / max(1.0, turnover * 0.001)) + 0.5 * max(0.0004, tick / mark)
    )


@njit(cache=True)
def audit(book, raw, net, details, trace, starting, segments, lots, delay, fraction):
    capital = starting
    max_deviation = 0.0
    count = 0
    max_share = 0.0
    timing = np.zeros(len(net), dtype=np.int64)
    checks = np.zeros_like(trace)
    orders = np.zeros((len(net), 20, 13))
    for month in range(len(segments)):
        begin, end = segments[month]
        previous = np.zeros(20)
        reserved = np.zeros(20)
        for t in range(begin, end):
            traded = details[t, :, 1].copy()
            final = details[t, :, 4].copy()
            known = np.empty(20)
            gain = 0.0
            changed = False
            for c in range(20):
                price = raw[t, c, 0]
                mark = raw[t, c, 1]
                fee = details[t, c, 2]
                interest = raw[t, c, 2] * previous[c]
                assert abs(details[t, c, 3] - interest) < 1.0e-6
                switched = abs(details[t, c, 0] - previous[c]) > lots[month, 0, c] * 1.0e-7
                changed = changed or switched
                known[c] = previous[c] * (price - raw[t, c, 6]) + reserved[c] - interest - fee
                base = known[c] + traded[c] * (mark - price) - final[c]
                if abs(base - details[t, c, 5]) >= 1.0e-6:
                    print(
                        "复算不同",
                        starting,
                        delay,
                        fraction,
                        t,
                        c,
                        base,
                        details[t, c, 5],
                        previous[c],
                        reserved[c],
                        traded[c],
                    )
                    print("前时点", trace[t - 1], checks[t - 1], orders[t - 1, c], details[t - 1, c])
                    raise ValueError("持仓或预留费用不同")
                if t != end - 1:
                    assert abs(final[c] - estimate(traded[c], mark, raw[t, c, 3], raw[t, c, 4])) < 1.0e-6
                gain += base
            first = 14 + delay if changed else 1
            when = -1
            if end - t > 6:
                for minute in range(first, 60):
                    gross = 0.0
                    for c in range(20):
                        gross += known[c] + traded[c] * (book[t, minute, c, 0] - raw[t, c, 0])
                    if gross < 0.05 * capital - 1.0e-7:
                        continue
                    value = gross
                    for c in range(20):
                        value -= estimate(traded[c], book[t, minute, c, 0], raw[t, c, 3], raw[t, c, 4])
                    if value >= 0.05 * capital:
                        when = minute
                        checks[t, 0] = when + 1
                        checks[t, 1] = value
                        checks[t, 2] = value
                        checks[t, 3] = capital
                        checks[t, 4] = when + 1 + delay
                        break
            assert trace[t, 0] == when + 1
            if when >= 0:
                timing[t] = 1
            if when >= 0 and when + 1 + delay < 60:
                for c in range(20):
                    q = traded[c]
                    if q == 0.0:
                        continue
                    quote = book[t, when, c, 0]
                    vol = raw[t, c, 3]
                    tick = raw[t, c, 4]
                    value = known[c] + q * (quote - raw[t, c, 0]) - estimate(q, quote, vol, tick)
                    if abs(value) < 1.0e-7:
                        if t == begin:
                            carry = 0.0
                        elif orders[t - 1, c, 2] == 0.0:
                            carry = details[t - 1, c, 4]
                        else:
                            former = raw[t - 1, c, 1]
                            carry = allowance(
                                abs(previous[c]) * former,
                                former,
                                raw[t - 1, c, 3],
                                raw[t - 1, c, 4],
                                2.0,
                                7.5,
                                4.0,
                            )
                        exact = (
                            previous[c] * (raw[t, c, 0] - raw[t, c, 6])
                            + carry
                            - details[t, c, 3]
                            - details[t, c, 2]
                        )
                        preceding = value
                        value = (
                            exact
                            + q * (quote - raw[t, c, 0])
                            - allowance(abs(q) * quote, quote, vol, tick, 2.0, 7.5, 4.0)
                        )
                        assert abs(preceding - value) < 1.0e-7
                    if value <= 0.0:
                        continue
                    lot = lots[month, 0, c]
                    minimum = math.ceil(lots[month, 1, c] / lot - 1.0e-6)
                    held = round(abs(q) / lot)
                    target = held // 2
                    if target < minimum:
                        continue
                    if held - target < minimum:
                        target = held
                    checks[t, 5] += target * lot * quote
                    direction = -1.0 if q > 0 else 1.0
                    side = 0 if q > 0 else 1
                    seen = 0
                    money = 0.0
                    first_fill = 0
                    last_fill = 0
                    for k in range(when + 1 + delay, min(when + 16 + delay, 60)):
                        available = book[t, k, c, 1 + side]
                        if available <= 0.0:
                            continue
                        allowed = int(fraction * available / lot + 1.0e-9)
                        clipped = min(allowed, target - seen)
                        if clipped < minimum:
                            continue
                        assert clipped * lot <= fraction * available + lot * 1.0e-7
                        max_share = max(max_share, clipped * lot / available)
                        avg = book[t, k, c, 3 + side] / available
                        assert avg > 0.0
                        if seen == 0:
                            first_fill = k + 1
                        last_fill = k + 1
                        seen += clipped
                        money += clipped * lot * avg
                        checks[t, 6] += 1
                        if seen == target:
                            break
                    item = orders[t, c]
                    item[0] = q
                    item[1] = target * lot * direction
                    item[2] = seen * lot * direction
                    item[3] = first_fill
                    item[4] = last_fill
                    item[5] = quote
                    item[6] = value
                    if seen == 0:
                        continue
                    assert first_fill > when + 1 + delay
                    count += 1
                    actual = seen * lot
                    filled = direction * actual
                    nominal = actual * quote
                    impact = 0.0002 * (1.0 + math.sqrt(nominal / max(1.0, vol * 0.001)))
                    paid = money * (1.0 + direction * impact)
                    commission = paid * 0.00075
                    drag = (paid - nominal) * direction + commission
                    closing = raw[t, c, 1]
                    left = math.copysign((held - seen) * lot, q)
                    reserve = estimate(left, closing, vol, tick)
                    movement = filled * (closing - quote)
                    saved = final[c] - reserve
                    change = movement + saved - drag
                    gain += change
                    traded[c] = left
                    final[c] = reserve
                    checks[t, 7] += nominal
                    checks[t, 8] += drag
                    checks[t, 9] += change
                    checks[t, 10] += movement
                    checks[t, 11] += saved
                    checks[t, 12] += 1
                    item[7] = money / actual
                    item[8] = commission
                    item[9] = drag - commission
                    item[10] = movement
                    item[11] = saved
                    item[12] = change
            max_deviation = max(max_deviation, abs(gain - net[t]))
            capital += gain
            previous = traded
            reserved = final
    return checks, orders, capital, max_deviation, max_share, count


def check(job):
    model, share, p, delay, wealth, year, other, initial, ending, expense, transactions, signals, filled = job
    src, weights, _ = CACHED[year, other]
    vol = ORIGINAL[year, other, delay, share][7]
    clock = src.clock
    book = BOOK[year, other]
    settings = np.array([initial, 10000.0, wealth, 7.5, 2.0, 4.0, share, 0.02], dtype=np.float64)
    trace = np.zeros((len(clock), 13))
    chosen = np.arange(len(clock)) % 6 == p
    valid = np.ones(len(clock), dtype=np.bool_)
    output = simulate(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        np.ascontiguousarray(weights[model]),
        chosen,
        delay // 60,
        settings,
        True,
        1,
        2,
        vol,
        book,
        1,
        0.05,
        0.0,
        0.5,
        trace,
        valid,
    )
    code, _, _, net, _, _, stats, detail = output
    assert code == 0 and abs(stats[1] - expense) < 1e-5 and stats[3] == transactions
    try:
        verification = audit(
            book, src.hour, net, detail, trace, initial, src.spans, src.lot, delay // 60, share
        )
    except (ValueError, AssertionError) as exc:
        print("出错参数", job, flush=True)
        raise ValueError(job) from exc
    compare, records, final, worst, ratio, fills = verification
    assert worst <= 1e-6 and abs(final - ending) <= 1e-5
    assert int(np.sum(compare[:, 0] > 0)) == signals and fills == filled
    np.testing.assert_allclose(compare, trace, atol=1.0e-5, rtol=0.0)
    rows = []
    for t, j in np.argwhere(records[:, :, 0] != 0.0):
        rows.append(
            [
                *job[:7],
                int(clock[t]),
                src.symbols[t, j],
                int(compare[t, 0]),
                int(compare[t, 4]),
                *records[t, j],
            ]
        )
    summary = [
        *job[:7],
        len(clock),
        signals,
        fills,
        int(compare[:, 6].sum()),
        ratio,
        worst,
        abs(final - ending),
        abs(compare - trace).max(),
    ]
    return summary, rows


def main(workers):
    started = time.time()
    prepare()
    saved = read(DIR / "verified.json")
    assert saved["engine"] == digest(Path(__file__).with_name("pressure_shock_engine.py"))
    queue = []
    for group, ref in saved["groups"].items():
        home = CHECK / group
        assert digest(home / "evidence.json") == ref
        meta = read(home / "evidence.json")
        assert digest(home / "annual.csv") == meta["files"]["annual.csv"]
        a = tab(home / "annual.csv")
        for r in a[(a.动作 == 1) & (a.连续 == 1)].itertuples():
            queue.append(
                [
                    r.策略,
                    r.参与率,
                    r.起点,
                    r.延迟,
                    r.复投,
                    r.年,
                    r.递补,
                    r.期初,
                    r.期末,
                    r.交易成本,
                    r.成交数,
                    r.触发数,
                    r.订单数,
                ]
            )
    assert len(queue) == 1440
    head, events = check(queue[0])
    print("第一组", head, flush=True)
    summaries = [head]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(check, x) for x in queue[1:]]):
            a, b = f.result()
            summaries.append(a)
            events.extend(b)
            if len(summaries) % 120 == 0:
                print(len(summaries), time.time() - started, flush=True)
    DEST.mkdir(exist_ok=True, parents=True)
    proof = {}
    for label, fields, rows in [
        ("audit", "小时 触发数 成交数 分笔 最高参与率 逐时差 结余差 触发差", summaries),
        (
            "actions",
            "整点 合约 决策分钟 允许成交时刻 持仓 申请量 实际量 首成交分钟 末成交分钟 触发价 浮动收益 成交均价 手续费 价格滑点 行情贡献 退出费用差 当时增量",
            events,
        ),
    ]:
        name = DEST / (label + ".csv")
        headers = ("方案 参与率 起点 延迟 复投 年 递补 " + fields).split()
        assert all(len(row) == len(headers) for row in rows)
        write_csv(name, headers, sorted(rows))
        proof[name.name] = digest(name)
    frozen(
        DEST / "proof.json",
        dict(
            code=digest(Path(__file__)),
            reference=digest(DIR / "verified.json"),
            files=proof,
            seconds=time.time() - started,
        ),
    )
    print(
        "逐时复核",
        len(summaries),
        sum(a[7] for a in summaries),
        len(events),
        max(a[-3] for a in summaries),
        max(a[-1] for a in summaries),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
