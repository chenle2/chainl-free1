from __future__ import annotations
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pressure_audit import HOME, CASES, tab
from pressure_inputs import load_data
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.position_signals import standardized
from pace_study import early_prices, restored

KEY = "cbb6f4d33158066e92976f18a023ffc529a50a4af3c9eb1c119642ed0e9fed50"
DIR = HOME / "intrahour-25/features"
PLAN = HOME / "intrahour-25.json"


def divide(x, y):
    result = np.full_like(x, np.nan, dtype=float)
    return np.divide(x, y, out=result, where=y > 1.0e-10)


def create(bars, qty, value):
    dollar = value.sum(2)
    signed = value[:, :, 1] - value[:, :, 0]
    high = dollar >= np.quantile(dollar, 0.75, axis=1, keepdims=True)
    low = ~high
    total = dollar.sum(1)
    imbalance = signed.sum(1)
    first = divide(signed[:, :45].sum(1), dollar[:, :45].sum(1))
    last = divide(signed[:, 45:].sum(1), dollar[:, 45:].sum(1))
    latest = divide(signed[:, -5:].sum(1), dollar[:, -5:].sum(1))
    rising = divide((signed * high).sum(1), (dollar * high).sum(1))
    stable = divide((signed * low).sum(1), (dollar * low).sum(1))
    net = divide(imbalance, total)
    average = divide(total, qty.sum((1, 2)))
    move = np.log(bars[:, -1, 3] / bars[:, 0, 0])
    prices = np.log(bars[:, :, 3])
    hourly = np.diff(prices, axis=1, prepend=np.log(bars[:, :1, 0]))
    rv = (hourly**2).sum(1)
    sigma = np.sqrt(rv)
    minute_impact = divide((hourly**2 * (hourly < 0.0)).sum(1), rv)
    end = np.log(bars[:, -1, 3] / average)
    last15 = np.log(bars[:, -1, 3] / bars[:, -15, 0])
    trend = np.sign(move)
    reversal = np.sign(last15)

    def roll(x, h):
        first = np.cumsum(x)
        out = np.full_like(x, np.nan)
        if len(out) >= h:
            out[h - 1 :] = first[h - 1 :] - np.r_[0.0, first[:-h]]
        return out

    volume_ratio = divide(total * 6, roll(total, 6))
    position = divide(bars[:, -1, 3] - bars[:, :, 2].min(1), bars[:, :, 1].max(1) - bars[:, :, 2].min(1))
    concentration = divide((dollar**2).sum(1), total**2)
    held = divide(np.sign(signed).sum(1), (dollar > 0).sum(1))
    arrays = [
        last,
        latest,
        last - first,
        rising,
        stable,
        rising - stable,
        held,
        end,
        net * volume_ratio,
        rising / (1.0 + abs(move) / 0.01),
        divide(roll(imbalance, 3), roll(total, 3)),
        sigma,
        concentration,
        minute_impact,
        (position - 1.0) * abs(net),
        divide(dollar[:, -15:].sum(1), total),
        np.maximum(net, 0.0) * (1.0 - position),
        net * np.where(trend * net < 0.0, 1.0, 0.0),
        (last - first) * ((last - first) * reversal > 0.0),
    ]
    return np.column_stack(arrays)


def preprocess(key):
    y, o = key
    d = load_data(y, o, True)
    get = early_prices if y == 2023 else restored
    size = len(read(PLAN)["design"]["特征"])
    values = np.full((len(d.clock), 20, size), np.nan)
    rows = []
    for ix, (a, b) in enumerate(d.spans):
        book = get(utc(d.clock[a])[:7])
        for j, coin in enumerate(d.symbols[a]):
            tape = book.markets[coin]
            assert tape.opening == d.clock[a] and len(tape.bars) % 60 == 0
            n = len(tape.bars) // 60
            prices = tape.bars.reshape(n, 60, 4)
            qty = tape.quantity.reshape(n, 60, 2)
            cash = tape.value.reshape(n, 60, 2)
            item = create(prices, qty, cash)
            assert item.shape == (n, size)
            if j < 2:
                np.testing.assert_allclose(
                    create(prices[:79], qty[:79], cash[:79]), item[:79], atol=1.0e-9, rtol=0, equal_nan=True
                )
            expected = d.series[ix, 960 : 960 + n, j]
            old = expected[:, [0, 3, 4, 5]]
            actual = np.column_stack(
                (prices[:, 0, 0], prices[:, -1, 3], qty.sum((1, 2)), qty[:, :, 1].sum(1))
            )
            bad = np.any(np.abs(actual - old) > np.maximum(abs(old) * 1.0e-7, 1e-7), axis=1)
            item[bad] = np.nan
            for h in (1, 2, 3, 4, 5):
                item[h:][bad[:-h], 8] = np.nan
            for h in (1, 2):
                item[h:][bad[:-h], 10] = np.nan
            limit = min(n, b - a - 2)
            # 收盘后预留一小时供信号处理。
            values[a + 2 : a + 2 + limit, j] = item[:limit]
            assert np.array_equal(d.clock[a + 2 : a + 2 + limit], d.clock[a : a + limit] + 7200)
            rows.append(
                [
                    y,
                    o,
                    utc(d.clock[a])[:7],
                    coin,
                    n,
                    int(bad.sum()),
                    limit,
                    int(np.isfinite(item[:limit]).all(1).sum()),
                ]
            )
    get.cache_clear()
    eligible = np.isfinite(values[:, :, 0])
    normalized = []
    for v in np.moveaxis(values, 2, 0):
        active = np.isfinite(v) & eligible
        keep = (active.sum(1) >= 12)[:, None] & active
        normalized.append(np.clip(standardized(np.where(keep, v, np.nan)), -2.0, 2.0))
    result = np.stack(normalized)
    assert np.isfinite(result).all()
    file = DIR / f"{y}-{o}.npz"
    np.savez_compressed(file, features=result, clock=d.clock)
    return file.name, digest(file), rows


def main():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    DIR.mkdir(exist_ok=True, parents=True)
    started = time.time()
    rows = []
    info = {}
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(preprocess, k) for k in CASES]):
            name, checksum, values = f.result()
            info[name] = checksum
            rows.extend(values)
    report = DIR / "coverage.csv"
    write_csv(report, "年 递补 月份 合约 源小时 异常 用于预测小时 完整小时".split(), sorted(rows))
    info[report.name] = digest(report)
    summary = tab(report)
    print(summary.groupby("递补")[["源小时", "异常", "用于预测小时", "完整小时"]].sum().values.tolist())
    frozen(
        DIR / "evidence.json",
        dict(code=digest(Path(__file__)), plan=KEY, files=info, seconds=time.time() - started),
    )


if __name__ == "__main__":
    main()
