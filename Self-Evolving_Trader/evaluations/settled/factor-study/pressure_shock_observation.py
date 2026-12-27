from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import time
import sys
import numpy as np
from normalized_2022 import prices, SYMBOL, EVENT as DELIVERY
from pressure_mark_validation import PRICES, load, STORAGE, MARK
from pressure_reset_wealth import SAMPLES
from pressure_minute_prices import OUTPUT
from pressure_shock_review import DEST as EVENT
from pressure_audit import HOME, tab
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc

DEST = HOME / "shock-markets-86"
SPEC = DEST.with_suffix(".json")
KEY = "d747f5995101560345652bc9eeed505cf9769685e4b45667094fe0b04447b7f6"
PLAN = read(SPEC)["design"]
RANGES = np.array(PLAN["阈值"])
ASSETS = PLAN["最少合约"]


def compatible(series, btc, length):
    before = series[:-length]
    after = series[length:]
    usable = (before > 0.0) & (after > 0.0) & np.isfinite(before) & np.isfinite(after)
    minus = np.divide(after, before, out=np.ones_like(after), where=usable) - 1.0
    count = usable.sum(1)
    eligible = (count >= ASSETS) & usable[:, btc]
    share = (minus < 0.0).sum(1) / np.maximum(count, 1)
    center = np.zeros(len(before))
    center[eligible] = np.nanmedian(np.where(usable[eligible], minus[eligible], np.nan), axis=1)
    if length == 15:
        trigger = eligible & (share >= 0.75) & (minus[:, btc] <= -0.01) & (center <= -0.015)
    elif length == 60:
        trigger = eligible & (share >= 0.75) & (minus[:, btc] <= -0.02)
    else:
        raise ValueError("观察间隔无效")
    stages = np.searchsorted(RANGES, -minus, side="right").astype(np.uint8)
    return trigger, stages, int((~usable).sum()), int((~eligible).sum())


def describe(series, btc):
    assert series.ndim == 2 and series.shape[1] == 20
    conditions = np.zeros((len(series), 22), dtype=np.uint8)
    incomplete = []
    for slot, duration in enumerate((15, 60)):
        trigger, stages, missing, times = compatible(series, btc, duration)
        conditions[duration:, slot] = trigger
        conditions[duration:, 2:] = np.maximum(conditions[duration:, 2:], stages)
        incomplete.extend((missing, times))
    return conditions, incomplete


def verify_deal(key):
    y, o = key
    view = STORAGE[key][0]
    if y == 2022:
        file = DEST / "eligible-hours.npy"
        if not file.exists():
            pending = file.with_suffix(".part")
            out = np.lib.format.open_memmap(
                pending, mode="w+", dtype="<f8", shape=(len(view.clock), 60, 20, 5)
            )
            out[:, :, :, 0] = MARK[key]
            out[:, :, :, 1:] = 0.0
            for a, b in view.spans:
                month = prices(utc(int(view.clock[a]))[:7])
                for j, name in enumerate(view.symbols[a]):
                    book = month.markets[name]
                    count = int(view.hour[a:b, j, 5].sum())
                    assert len(book.bars) >= count * 60 and a + count <= b
                    if len(book.bars) != count * 60:
                        assert name == SYMBOL and int(view.clock[a]) + len(book.bars) * 60 == DELIVERY
                        assert int(view.clock[a + count]) == DELIVERY // 3600 * 3600
                    out[a : a + count, :, j, 1:3] = book.quantity[: count * 60].reshape(count, 60, 2)
                    out[a : a + count, :, j, 3:5] = book.value[: count * 60].reshape(count, 60, 2)
            out.flush()
            del out
            pending.replace(file)
    else:
        file = OUTPUT / f"{y}-{o}.npy"
        assert digest(file) == read(OUTPUT / "register.json")["files"][file.name]
    raw = np.load(file, mmap_mode="r", allow_pickle=False)
    assert raw.shape == (len(view.clock), 60, 20, 5)
    np.testing.assert_array_equal(raw[:, :, :, 0], MARK[key])
    for i, (a, b) in enumerate(view.spans):
        part = raw[a:b, :, :, 1:]
        np.testing.assert_array_equal(part[:, :25].transpose(0, 2, 1, 3), view.minute[a:b, :, :, 1:])
        assert np.isfinite(part).all() and np.min(part) >= 0.0
        last = part[-1, 18:].transpose(1, 0, 2)
        np.testing.assert_array_equal(last[:, :, :2], view.exit[i, :, :, :, 0])
        np.testing.assert_array_equal(last[:, :, 2:], view.exit[i, :, :, :, 1])
    return digest(file)


def prepare(key):
    y, o = key
    traded = verify_deal(key)
    panel = STORAGE[key][0]
    path = DEST / f"{y}-{o}.npy"
    full = np.zeros((len(panel.clock), 60, 22), dtype=np.uint8)
    report = []
    for i, (a, b) in enumerate(panel.spans):
        stamp = int(panel.clock[a])
        names = list(panel.symbols[a])
        btc = names.index("BTCUSDT")
        x = PRICES[key][a:b, :, :, 3].reshape(-1, 20)
        alerts, gaps = describe(x, btc)
        for end in (160, len(x) // 2, len(x) - 1):
            left, _ = describe(x[:end], btc)
            np.testing.assert_array_equal(left, alerts[:end])
        full[a:b] = alerts.reshape(-1, 60, 22)
        any_alert = alerts[:, :2].any(1)
        high = alerts[:, 2:].max(1)
        stage = alerts[:, 2:]
        checks = 0
        if y == 2025 and i == 9:
            file = EVENT / "market.csv"
            assert digest(file) == read(EVENT / "proof.json")["files"][file.name]
            records = tab(file)
            index = ((records.时间.to_numpy() - stamp) // 60) - 1
            assert np.all(stamp + (index + 1) * 60 == records.时间.to_numpy())
            np.testing.assert_array_equal(alerts[index, :2], records[["短期条件", "小时条件"]])
            checks = len(records)
        count = np.count_nonzero(any_alert & ~np.r_[False, any_alert[:-1]])
        report.append(
            [
                y,
                o,
                i + 1,
                len(x),
                *gaps,
                int(alerts[:, 0].sum()),
                int(alerts[:, 1].sum()),
                int(any_alert.sum()),
                int(count),
                *[np.count_nonzero(high >= level) for level in range(1, 5)],
                *[np.count_nonzero((high >= level) & any_alert) for level in range(1, 5)],
                np.count_nonzero(stage >= 2),
                np.count_nonzero((stage >= 2) & any_alert[:, None]),
                checks,
            ]
        )
    np.save(path, full, allow_pickle=False)
    return report, path.name, digest(path), traded


def main(n):
    begin = time.time()
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    assert 1 <= n <= 6
    load()
    DEST.mkdir(exist_ok=True, parents=True)
    rows = {}
    checks = {}
    data = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        jobs = {pool.submit(prepare, k): k for k in SAMPLES}
        for f in as_completed(jobs):
            selected = jobs[f]
            body, name, code, trades = f.result()
            checks[name] = code
            data[name] = trades
            rows[selected] = body
            print(name, len(body), time.time() - begin, flush=True)
    table = [r for k in SAMPLES for r in rows[k]]
    header = "年 递补 月 分钟 短缺项 短无效 长缺项 长无效 短警告 长警告 警告分钟 警告段 跌幅15 跌幅25 跌幅40 跌幅55 同跌幅15 同跌幅25 同跌幅40 同跌幅55 跌幅合约次 同跌合约次 核验记录".split()
    assert len(table) == 72 and sum(r[-1] for r in table) == 1521
    assert all(len(r) == len(header) for r in table)
    file = DEST / "overview.csv"
    write_csv(file, header, table)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            trades=data,
            states=checks,
            months=digest(file),
            seconds=time.time() - begin,
        ),
    )
    print("完成逐分钟核对", len(table), time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
