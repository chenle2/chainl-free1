from __future__ import annotations
import time
from pathlib import Path
import numpy as np
from pressure_deadline_select import FEES, STUDY as EXITS, METHODS, simulate
from pressure_prepared import STORAGE, view_at, RULES
from pressure_reset_wealth import reset_span
from pressure_net_orders import WEIGHTS
from pressure_mark_validation import PRICES, load
from pressure_start_risk import simulate_month, DEST as PRIOR
from pressure_audit import HOME, tab
from pressure_engine import allowance
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.volume_allocation import match_volume

DEST = HOME / "decline-85"
SPEC = DEST.with_suffix(".json")
KEY = "b4f965ff31cbdfbb6aa914cbd2eb36e6d9bdd1fc9728724b933d6cd3b11a0820"
PLAN = read(SPEC)["design"]
TIME = PLAN["窗口"]
OCT = (2025, 0)
MONTH = 9


def indicators(values, btc):
    now = values[-1]
    scores = []
    for duration in (5, 15, 60, 360):
        returns = now / values[-(duration + 1)] - 1.0
        measure = [returns[btc], np.mean(returns < 0.0), np.median(returns)]
        scores.extend(measure)
    flag15 = scores[3] <= -0.01 and scores[4] >= 0.75 and scores[5] <= -0.015
    flag60 = scores[6] <= -0.02 and scores[7] >= 0.75
    return [*scores, int(flag15), int(flag60)]


def tape():
    base = STORAGE[OCT][0]
    a, b = base.spans[MONTH]
    names = tuple(base.symbols[a])
    quotes = PRICES[OCT][a:b, :, :, 3].reshape(-1, 20)
    origin = int(base.clock[a])
    anchor = (TIME - origin) // 60
    assert origin + anchor * 60 == TIME and np.all(np.isfinite(quotes[anchor - 600 : anchor + 1441]))
    points = []
    for k in range(anchor - 80, anchor + 1441):
        scores = indicators(quotes[k - 361 : k], names.index("BTCUSDT"))
        points.append([origin + k * 60, *scores])
    return names, quotes, origin, anchor, points


def checked(start, ceiling, delay):
    earlier, error = simulate_month(OCT, MONTH, start, ceiling, delay)
    assert not error
    baseline, nav = earlier
    src, a, b = reset_span(view_at(OCT, 0.0), MONTH)
    rule = METHODS["预防"]
    _, kind, _, _, maximum = RULES["规则"][rule]
    risk = STORAGE[OCT][4][rule][a:b]
    depth = STORAGE[OCT][3][delay, 0.01][a:b]
    method = 52
    weight = WEIGHTS[2025, 0, 56][method][a:b]
    _, stride, turn, _, _ = METHODS["选项"][method]
    assert stride == 1
    accel, speed, period, condition, _ = EXITS["参数"][23]
    params = np.asarray([start, ceiling, 0, *FEES[0], 4.0, 0.01, turn])
    status, _, _, gain, _, _, _, ledger = simulate(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        weight,
        np.ones(b - a, dtype=np.bool_),
        delay // 60,
        params,
        True,
        period,
        accel,
        speed,
        condition,
        depth,
        risk,
        kind,
        maximum,
        np.zeros(3),
    )
    assert not status and abs(start + gain.sum() - baseline[3]) < 1.0e-6
    marked = PRICES[OCT][a:b, 59, :, 3]
    adjustment = np.zeros_like(gain)
    for t, j in zip(*np.nonzero(ledger[:-1, :, 1]), strict=True):
        held = ledger[t, j, 1]
        price = marked[t, j]
        close = src.hour[t, j, 1]
        vol, tick = src.hour[t, j, 3:5]
        adjustment[t] += (
            held * (price - close)
            + ledger[t, j, 4]
            - allowance(abs(held) * price, price, vol, tick, 2.0, 7.5, 4.0)
        )
    np.testing.assert_allclose(nav[59::60], start + gain.cumsum() + adjustment, atol=1.0e-6, rtol=0.0)
    return nav, src, ledger


def steps(src, ledger, t, ceiling, delay):
    step, minimum, notional = src.lot[MONTH]
    frame = src.hour[t]
    assert np.all(frame[:, 5] > 0.0)
    offset = delay // 60
    cut = src.minute[t, :, offset : offset + 15]
    prev = ledger[t, :, 9]
    goal = ledger[t, :, 0]
    budget = 0.98 * min(ceiling, ledger[t, 0, 11])
    filled, _, _, grid, _ = match_volume(
        prev, goal, step, minimum, notional, budget, 0.25, 0.01, cut[:, :, 0], cut[:, :, 1:3], cut[:, :, 3:5]
    )
    np.testing.assert_allclose(filled, ledger[t, :, 1], atol=1.0e-6, rtol=1.0e-10)
    orders = np.zeros((60, 20, 5))
    orders[0, :, 4] = ledger[t, :, 3]
    for j, h in zip(*np.nonzero(grid), strict=True):
        q = step[j] * grid[j, h]
        side = int(q > 0.0)
        size = cut[j, h, 1 + side]
        assert np.abs(q) <= 0.01 * size + step[j] * 1.0e-7
        px = cut[j, h, 3 + side] / size
        op = frame[j, 0]
        costs = 0.0002 * (1.0 + np.sqrt(abs(filled[j] - prev[j]) * op / max(1.0, 0.001 * frame[j, 3])))
        slip = abs(q) * px * costs
        fee = abs(q * px + slip) * 0.00075
        orders[offset + h, j, :4] = [q, px, slip, fee]
    exact = (orders[:, :, 0] * (orders[:, :, 1] - frame[None, :, 0]) + orders[:, :, 2] + orders[:, :, 3]).sum(
        0
    )
    np.testing.assert_allclose(exact, ledger[t, :, 2], atol=1.0e-6, rtol=1.0e-10)
    held = prev + orders[:, :, 0].cumsum(0)
    held[abs(held) < step * 1.0e-7] = 0.0
    return np.concatenate((held[:, :, None], orders), axis=2)


def record(anchor, src, nav, ledger, quotes, ceiling, lag):
    first = (anchor - 81) // 60
    last = (anchor + 1440) // 60 + 1
    tape = np.concatenate([steps(src, ledger, t, ceiling, lag) for t in range(first, last)])
    start = anchor - 80
    pos = tape[start - first * 60 - 1 : anchor + 1440 - first * 60]
    prices = quotes[start - 1 : anchor + 1440]
    quantity = pos[:, :, 0]
    cost = np.zeros_like(quantity)
    for k, j in zip(*np.nonzero(quantity), strict=True):
        frame = src.hour[(start - 1 + k) // 60, j]
        cost[k, j] = allowance(
            abs(quantity[k, j]) * prices[k, j], prices[k, j], frame[3], frame[4], 2.0, 7.5, 4.0
        )
    motion = quantity[:-1] * np.diff(prices, axis=0)
    common = quantity[:-1] * prices[:-1] * np.median(prices[1:] / prices[:-1] - 1.0, axis=1, keepdims=True)
    trade = pos[1:, :, 1] * (prices[1:] - pos[1:, :, 2])
    slip, fee, funding = -pos[1:, :, 3], -pos[1:, :, 4], -pos[1:, :, 5]
    reserve = -np.diff(cost, axis=0)
    terms = np.stack((common, motion - common, trade, slip, fee, funding, reserve), axis=2)
    balances = nav[start - 1 : anchor + 1440]
    np.testing.assert_allclose(terms.sum((1, 2)), np.diff(balances), atol=1.0e-6, rtol=0.0)
    return quantity, prices, cost, terms, balances


def audit(key, row, market):
    cap, lag, group, year, month = key
    before = row.期初
    symbols, quotes, origin, anchor, signals = market
    nav, src, ledger = checked(before, cap, lag)
    assert int(src.clock[0]) == origin and abs(nav[-1] - row.期末) < 1.0e-6
    quantity, prices, cost, terms, balances = record(anchor, src, nav, ledger, quotes, cap, lag)
    start = 80
    assert len(signals) == len(quantity) == len(balances)
    events = []
    legs = []
    timeline = []
    for i, v in enumerate(balances):
        notional = quantity[i] * prices[i]
        timeline.append(
            [
                *key,
                signals[i][0],
                v,
                v - balances[start],
                abs(notional).sum(),
                notional.sum(),
                *signals[i][-2:],
            ]
        )
    for horizon in PLAN["观测小时"]:
        end = start + horizon * 60
        combined = terms[start:end].sum(0)
        asset = combined.sum(1)
        measured = balances[end] - balances[start]
        assert abs(measured - asset.sum()) < 1.0e-6
        dip = start + int(np.argmin(balances[start : end + 1]))
        peak = start + int(np.argmax(balances[start : end + 1]))
        amounts = quantity[start] * prices[start]
        exposure = quantity[start:end] * prices[start:end]
        sums = combined.sum(0)
        diff = quantity[start + 1 : end + 1] - quantity[start:end]
        head = [*key, horizon]
        events.append(
            [
                *head,
                balances[start],
                balances[end],
                measured,
                100.0 * measured / balances[start],
                balances[dip] - balances[start],
                signals[dip][0],
                balances[peak] - balances[start],
                signals[peak][0],
                abs(amounts).sum(),
                amounts.sum(),
                *sums,
                np.count_nonzero(np.abs(diff) > 1.0e-8),
                abs(exposure).sum(1).mean(),
                exposure.sum(1).mean(),
            ]
        )
        for j, name in enumerate(symbols):
            legs.append(
                [
                    *head,
                    name,
                    amounts[j],
                    quantity[start, j],
                    quantity[end, j],
                    prices[start, j],
                    prices[end, j],
                    100.0 * (prices[end, j] / prices[start, j] - 1.0),
                    asset[j],
                    *combined[j],
                    abs(diff[:, j]).sum(),
                    cost[start, j],
                    cost[end, j],
                ]
            )
    return events, legs, timeline


def main():
    begin = time.time()
    assert digest(SPEC) == KEY and all(digest(Path(f)) == k for f, k in read(SPEC)["inputs"].items())
    proof = read(PRIOR / "proof.json")
    assert all(digest(PRIOR / f) == h for f, h in proof["files"].items())
    data = tab(PRIOR / "months.csv")
    sample = data[(data.年 == 2025) & (data.月 == 10) & (data.递补 == 0)]
    ready = {(r.上限, r.延迟, r.样本, r.开始年, r.开始月): r for r in sample.itertuples()}
    assert len(ready) == len(sample)
    load()
    market = tape()
    jobs = [(cap, lag, *choice) for choice in PLAN["起点"] for cap in PLAN["上限"] for lag in PLAN["延迟"]]
    rows = [audit(k, ready[k], market) for k in jobs]
    items, assets, timeline = ([v for group in rows for v in group[i]] for i in range(3))
    assert len(items) == 96 and len(assets) == 1920
    paths = tab(PRIOR / "profiles.csv")
    count = 0
    for line in paths[paths.窗口小时 == TIME].itertuples():
        k = (line.上限, line.延迟, line.样本, line.开始年, line.开始月)
        if k not in jobs:
            continue
        hit = [x for x in items if tuple(x[:5]) == k and x[5] == 1]
        assert len(hit) == 1 and abs(hit[0][9] - line.最差小时) < 1.0e-7
        count += 1
    assert count > 0
    DEST.mkdir(parents=True, exist_ok=True)
    head = "上限 延迟 样本 开始年 开始月 "
    detail = " 同向 选币 成交时点 滑点 手续费 资金费 退出准备变动 "
    stats = (
        head
        + "小时 期初 期末 净收益 收益率 最低 低点 最高 高点 初始总仓 初始净仓"
        + detail
        + "成交次数 平均总仓 平均净仓"
    )
    labels = (
        head
        + "小时 合约 初始名义 期初数量 期末数量 期初价 期末价 涨跌 净收益"
        + detail
        + "成交量 期初准备 期末准备"
    )
    clock = head + "时间 可退出净值 相对起点 总仓 净仓 短期条件 小时条件"
    signal = (
        "时间 "
        + " ".join(f"比特币{v} 下跌占比{v} 中位数{v}" for v in (5, 15, 60, 360))
        + " 短期条件 小时条件"
    )
    files = {}
    for name, title, table in [
        ("overview", stats, items),
        ("assets", labels, assets),
        ("path", clock, timeline),
        ("market", signal, market[4]),
    ]:
        assert all(len(row) == len(title.split()) for row in table), name
        dest = DEST / (name + ".csv")
        write_csv(dest, title.split(), table)
        files[dest.name] = digest(dest)
    frozen(
        DEST / "proof.json",
        dict(
            registered=KEY,
            source=digest(Path(__file__)),
            files=files,
            checks=count,
            seconds=time.time() - begin,
        ),
    )
    print("核对结束", len(items), len(assets), len(timeline), count, time.time() - begin)


if __name__ == "__main__":
    main()
