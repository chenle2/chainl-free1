from __future__ import annotations
import math
import numpy as np
from numba import njit
from sim.volume_allocation import match_volume
from pressure_engine import allowance

from pathlib import Path
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import estimate, write_csv
from pressure_minute_ledger import evidence, setup, TRUTH, CACHED, ORIGINAL, PRICES, LIMIT, PRIOR, run_year
from pressure_dislocation import DIR, START


@njit(cache=True)
def expense(q, ref, price, volume, full):
    impact = 2.0 * (1.0 + math.sqrt(abs(full) * ref / max(1.0, volume * 0.001)))
    fill = price * (1.0 + math.copysign(impact / 10000.0, q))
    return q * fill + abs(q) * fill * 0.00075


@njit(cache=True)
def reconstruct(
    hour,
    minute,
    final_tape,
    lots,
    spans,
    net,
    detail,
    close,
    lag,
    participation,
    reinvest,
    start,
    ceiling,
    first,
):
    n = hour.shape[0]
    ledger = np.zeros((1440, 20, 4))
    nav = np.zeros((n, 60))
    position = np.zeros((n, 60))
    largest = np.zeros((n, 60))
    turnover = np.zeros(5)
    origin = start
    for m in range(12):
        left = spans[m, 0]
        right = spans[m, 1]
        step = lots[m, 0]
        for t in range(left, right):
            frame = hour[t]
            old = np.zeros(20)
            reserve = np.zeros(20)
            last = t + 1 == right
            if t > left:
                old = detail[t - 1, :, 1].copy()
                reserve = detail[t - 1, :, 4].copy()
            actual = detail[t, :, 1]
            target = detail[t, :, 0]
            prior = np.where(frame[:, 5] > 0.0, old, 0.0)
            changed = np.any(np.abs(target - old) > step * 1.0e-7)
            duration = min(15, (right - t) * 60 - 42 - lag)
            limit = 0.98 * (origin if reinvest else min(origin, ceiling))
            delta = np.zeros((20, duration), dtype=np.int64)
            event = minute[t, :, lag : lag + duration]
            if changed:
                units, _, _, delta, _ = match_volume(
                    prior,
                    target,
                    step,
                    lots[m, 1],
                    lots[m, 2],
                    limit,
                    0.25,
                    participation,
                    event[:, :, 0],
                    event[:, :, 1:3],
                    event[:, :, 3:5],
                )
                assert np.max(np.abs(units - actual) / step) < 1.0e-5
            before = reserve - detail[t, :, 3] - old * frame[:, 6]
            for j in range(20):
                inverse = frame[j, 5] == 0.0
                held = old[j]
                current = actual[j]
                volume = frame[j, 3]
                tick = frame[j, 4]
                balance = before[j]
                change = current - held
                spent = 0.0
                terminal = round(abs(current) / step[j]) if last else 0
                final_expense = 0.0
                if inverse:
                    balance += held * frame[j, 0] - detail[t, j, 2]
                    held = 0.0
                    spent = detail[t, j, 2]
                if not changed and held == 0.0 and current == 0.0 and balance == 0.0:
                    continue
                for k in range(60):
                    if changed and not inverse and lag <= k < lag + duration:
                        trade = delta[j, k - lag]
                        if trade != 0:
                            q = trade * step[j]
                            side = int(q > 0)
                            quote = event[j, k - lag, 3 + side] / event[j, k - lag, 1 + side]
                            amount = expense(q, frame[j, 0], quote, volume, change)
                            balance -= amount
                            spent += amount - q * frame[j, 0]
                            held += q
                            turnover[0] += 1.0
                    if last and k >= 18 and terminal:
                        side = int(current < 0.0)
                        qty = final_tape[m, j, k - 18, side, 0]
                        money = final_tape[m, j, k - 18, side, 1]
                        take = min(terminal, math.floor(qty * participation / step[j] + 1.0e-9))
                        if take:
                            q = -math.copysign(take * step[j], current)
                            amount = expense(q, frame[j, 1], money / qty, volume, current)
                            balance -= amount
                            held += q
                            final_expense += amount - q * frame[j, 1]
                            terminal -= take
                            turnover[1] += 1.0
                    if abs(held) < step[j] * 1e-6:
                        held = 0.0
                    price = close[t, k, j]
                    if first <= t < first + 24:
                        idx = (t - first) * 60 + k
                        ledger[idx, j, 0] = held
                        ledger[idx, j, 1] = balance
                        ledger[idx, j, 2] = (
                            balance
                            + held * price
                            - allowance(abs(held) * price, price, volume, tick, 2.0, 7.5, 4.0)
                        )
                        ledger[idx, j, 3] = origin
                    if not held:
                        nav[t, k] += balance
                    else:
                        assert 0.0 < price < np.inf
                        size = abs(held) * price
                        nav[t, k] += (
                            balance + held * price - allowance(size, price, volume, tick, 2.0, 7.5, 4.0)
                        )
                        position[t, k] += size
                        largest[t, k] = max(largest[t, k], size)
                assert not terminal
                assert abs(held - (0.0 if last else current)) <= step[j] * 1.0e-6
                turnover[2] = max(turnover[2], abs(spent - detail[t, j, 2]))
                if last:
                    turnover[3] = max(turnover[3], abs(final_expense - detail[t, j, 4]))
            turnover[4] = max(turnover[4], abs(nav[t, -1] - net[t]))
            nav[t] += origin
            origin += net[t]
    assert np.max(turnover[2:]) < 1.0e-5
    return nav.ravel(), ledger


TIMES = [
    20 * 60,
    20 * 60 + 30,
    21 * 60,
    21 * 60 + 15,
    21 * 60 + 20,
    21 * 60 + 21,
    21 * 60 + 22,
    21 * 60 + 26,
    21 * 60 + 30,
    21 * 60 + 36,
    22 * 60,
    22 * 60 + 21,
    23 * 60,
    24 * 60,
]


def inspect(model, phase, delay, capital_type, ref, index):
    job = model, 0.01, capital_type, phase, delay
    begin, final, trades = TRUTH[(*job, 2025, 0)]
    src, series, _ = CACHED[2025, 0]
    cols = PRIOR["方案"].index(model)
    cfg = [begin, 10000.0, capital_type, 7.5, 2.0, 4.0, 0.01, LIMIT[model]]
    depth = ORIGINAL[2025, 0, delay, 0.01][7]
    first = int(src.clock.searchsorted(START))
    metrics, net, _, details = run_year(
        src, series[cols], np.arange(len(src.clock)) % 6 == phase, delay, cfg, True, 1, 2, depth
    )
    assert abs(begin + net.sum() - final) < 1.0e-5 and metrics[10] == trades
    nav, ledger = reconstruct(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        details,
        PRICES[2025, 0],
        delay // 60,
        0.01,
        capital_type,
        begin,
        10000.0,
        first,
    )
    np.testing.assert_allclose(nav[59::60], begin + net.cumsum(), atol=1.0e-5, rtol=0.0)
    prices = PRICES[2025, 0][first : first + 24].reshape(1440, 20)
    spot = src.symbols[first]
    assert np.array_equal(spot, ref["symbols"])
    volume = np.repeat(src.hour[first : first + 24, :, 3], 60, axis=0)
    tick = np.repeat(src.hour[first : first + 24, :, 4], 60, axis=0)
    series = ledger[:, :, 2]
    current = series.sum(1) + np.max(ledger[:, :, 3], axis=1)
    reference = nav[60 * first : 60 * (first + 24)]
    # 空仓时跳过的品种不记录起始净值。
    if not np.allclose(current, reference, rtol=0.0, atol=1.0e-6):
        allowed = (ledger[:, :, 3] == 0.0).all(1)
        current[allowed] = reference[allowed]
    np.testing.assert_allclose(current, reference, atol=1.0e-6, rtol=0.0)
    baseline = nav[60 * first - 1]

    def value(quote):
        parts = (
            ledger[:, :, 1]
            + ledger[:, :, 0] * quote
            - estimate(
                abs(ledger[:, :, 0]) * quote,
                quote,
                volume,
                tick,
                dict(slippage=2.0, commission=7.5, spread=4.0),
            )
        )
        return parts

    m = ref["markPriceKlines"][:, :, 3]
    q = ref["indexPriceKlines"][:, :, 3]
    marked = value(m)
    unlevered = value(q)
    prior = np.repeat(np.r_[np.zeros((1, 20)), series[59::60][:-1]].cumsum(0), 60, axis=0)
    real = series + prior
    corrected = marked + prior
    adjusted = unlevered + prior
    np.testing.assert_allclose(baseline + real.sum(1), reference, rtol=0.0, atol=1e-5)
    complete = np.column_stack((reference, baseline + corrected.sum(1), baseline + adjusted.sum(1)))
    signal = [*index]
    account = []
    coins = []
    for minutes in TIMES:
        k = minutes - 1
        instant = START + minutes * 60
        account.append(
            [
                *signal,
                instant,
                *complete[k],
                float(np.sum(abs(ledger[k, :, 0]) * prices[k])),
                float(np.sum(ledger[k, :, 0] * prices[k])),
            ]
        )
        for j, name in enumerate(spot):
            coins.append(
                [
                    *signal,
                    instant,
                    name,
                    ledger[k, j, 0],
                    prices[k, j],
                    m[k, j],
                    q[k, j],
                    real[k, j],
                    corrected[k, j],
                    adjusted[k, j],
                ]
            )
    blocks = []
    for start, stop in [
        (1260, 1281),
        (1281, 1282),
        (1281, 1286),
        (1281, 1296),
        (1281, 1341),
        (1260, 1341),
        (1200, 1341),
        (1260, 1320),
    ]:
        a = start - 1
        b = stop - 1
        increase = real[b] - real[a]
        lead = np.argmin(increase)
        highest = np.argmax(increase)
        blocks.append(
            [
                *signal,
                start,
                stop,
                *list(complete[b] - complete[a]),
                *list(100.0 * (complete[b] / complete[a] - 1.0)),
                spot[lead],
                increase[lead],
                spot[highest],
                increase[highest],
            ]
        )
    return account, coins, blocks


def main():
    evidence()
    setup(2025, 0)
    assert digest(DIR / "reference.npz") == read(DIR / "market.json")["values"]
    with np.load(DIR / "reference.npz", allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files}
    parts = [[], [], []]
    for i in (0, 20, 41, 50):
        for phase in range(6):
            for lag in (180, 600):
                for funding in (0, 1):
                    item = (i, phase, lag, funding)
                    rows = inspect(*item, ref, item)
                    for source, dest in zip(rows, parts, strict=True):
                        dest.extend(source)
    prior = "策略 起点 延迟 复投 "
    results = {}
    for idx, key, title in [
        (0, "equity", "时刻 成交价净值 标记价净值 指数价净值 名义仓位 净持仓"),
        (1, "coins", "时刻 合约 持仓 成交价 标记价 指数价 累计收益 标记累计 指数累计"),
        (
            2,
            "events",
            "起分钟 止分钟 成交价损益 标记价损益 指数价损益 成交收益率 标记收益率 指数收益率 最差合约 主要损失 最好合约 主要盈利",
        ),
    ]:
        f = DIR / (key + ".csv")
        headers = (prior + title).split()
        assert all(len(q) == len(headers) for q in parts[idx])
        write_csv(f, headers, parts[idx])
        results[f.name] = digest(f)
    frozen(
        DIR / "review.json",
        dict(source=digest(Path(__file__)), market=digest(DIR / "market.json"), cases=96, files=results),
    )
    print([q for q in parts[2] if q[:4] == [41, 3, 600, 1] and q[4:6] == [1281, 1341]])
    print(utc(START), len(parts[0]), len(parts[1]), len(parts[2]))


if __name__ == "__main__":
    main()
