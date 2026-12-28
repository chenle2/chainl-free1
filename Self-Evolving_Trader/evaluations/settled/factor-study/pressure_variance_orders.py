from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.basket import timestamp
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_shock_orders import STORAGE, FEED, SIGNAL, WEIGHTS, PRICES_FLAT, PRICES, OLD
from pressure_recovery_orders import normalize, select, DEST as COMPARISON
from pressure_shock_execution import enact
from pressure_prepared import view_at
from pressure_reset_wealth import reset_span
from pilot_capped_engine import run
from pilot_capped import settings, DEST as SMALL
from pressure_audit import HOME, tab

DEST = HOME / "minute-recovery-119"
SPEC = DEST.with_suffix(".json")
KEY = "ea62ca3ec58ab84771c7540074e52b6f249068ebdca71481b15544e581d999a6"
PLAN = read(SPEC)["design"]
WINDOW = (2025, 0)
VARIANTS = {}
ARCHIVE = {}
FIXED = {}
SMALL_REFERENCE = {}


def setup():
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    normalize()
    for mode in (0, 4):
        select(mode)
        VARIANTS[mode] = SIGNAL[WINDOW]
    source = STORAGE[WINDOW][0]
    for date in PLAN["日期"]:
        folder = HOME / "trade-crosscheck-105" / date
        proofs = read(folder / "proof.json")
        assert all(digest(folder / f) == h for f, h in proofs["files"].items())
        idx = int(source.clock.searchsorted(timestamp(date)))
        assert source.clock[idx] == timestamp(date)
        columns = [proofs["names"].index(name) for name in source.symbols[idx]]
        raw = np.load(folder / "comparisons.npy", allow_pickle=False)[columns]
        actual = FEED[WINDOW][idx : idx + 24].reshape(1440, 20, 5)[:, :, 1:]
        np.testing.assert_array_equal(
            np.concatenate(
                (raw[:, 0, :, :, 0].transpose(1, 0, 2), raw[:, 0, :, :, 1].transpose(1, 0, 2)), axis=2
            ),
            actual,
        )
        ARCHIVE[idx] = raw
    old = tab(COMPARISON / "months.csv")
    cases = old[(old.样本 == "原名单") & (old.年 == 2025) & (old.月 == 10) & old.确认.isin([0, 4])]
    for r in cases.itertuples():
        FIXED[r.上限, r.延迟, r.确认, r.行动, r.等待] = r
    assert len(FIXED) == 48
    ref = SMALL / "annual.csv"
    assert digest(ref) == read(SMALL / "proof.json")["files"][ref.name]
    grid = tab(ref)
    for r in grid[(grid.方式 == 2) & (grid.年 == 2025)].itertuples():
        SMALL_REFERENCE[(r.进场分钟, r.高费用, r.退出等待)] = r
    assert len(SMALL_REFERENCE) == 12


def adjust(raw, rule):
    if rule in (0, 1, 2):
        return raw[:, rule]
    original = raw[:, 0].copy()
    if rule == 4:
        unknown = ~np.all(np.isclose(raw[:, 0], raw[:, 1], rtol=1.0e-8, atol=1.0e-7), axis=(2, 3))
        original[unknown] = 0.0
        return original
    assert rule == 3
    size = raw[:, :, :, :, 0]
    value = raw[:, :, :, :, 1]
    price = np.divide(value, size, out=np.zeros_like(value), where=size > 0.0)
    least = np.min(size, axis=1)
    marginal = np.stack((np.min(price[:, :, :, 0], axis=1), np.max(price[:, :, :, 1], axis=1)), axis=2)
    return np.stack((least, marginal * least), axis=-1)


def altered(rule):
    base = FEED[WINDOW]
    if rule == 0:
        return base
    copy = base.copy()
    for start, raw in ARCHIVE.items():
        updated = adjust(raw, rule)
        assert (updated >= 0.0).all()
        after = copy[start : start + 24].reshape(1440, 20, 5)
        after[:, :, 1:3] = updated[:, :, :, 0].transpose(1, 0, 2)
        after[:, :, 3:5] = updated[:, :, :, 1].transpose(1, 0, 2)
    return copy


def evaluate(rule):
    feed = altered(rule)
    a, b = STORAGE[WINDOW][0].spans[9]
    src, start, end = reset_span(view_at(WINDOW, 0.0), 9)
    assert a == start and b == end
    deal = feed[a:b]
    books = src.minute.copy()
    books[:, :, :, 1:] = deal[:, :25, :, 1:].transpose(0, 2, 1, 3)
    major = []
    tests = []
    small = []
    for key in sorted(FIXED):
        amount, lag, signal, method, wait = key
        steps = (
            [(method, signal)]
            if not (method == 2 and signal == 0 and wait == 1)
            else [(method, signal), (0, -1)]
        )
        for action, base in steps:
            control = FIXED[key] if action else None
            original = OLD[amount, lag, "原名单", 2023, 1, 2025, 10]
            opening = original.期初 if control is None else control.期初
            nominal = WEIGHTS[2025, 0, 56][52][a:b]
            volume = STORAGE[WINDOW][3][lag, 0.01][a:b]
            risk = STORAGE[WINDOW][4][8][a:b]
            mark = PRICES_FLAT[WINDOW][a * 60 : b * 60]
            input_data = (
                VARIANTS[signal][a * 60 : b * 60] if action else np.zeros_like(VARIANTS[0][a * 60 : b * 60])
            )
            route = np.zeros(len(input_data))
            reset = 0 if action == 0 else 2
            arguments = (
                src.hour,
                books,
                src.exit,
                src.lot,
                src.spans,
                nominal,
                volume,
                risk,
                deal,
                mark,
                input_data,
            )
            if action == 10:
                stage = FIXED[amount, lag, signal, 2, wait]
                prior = enact(*arguments, stage.期初, amount, lag // 60, 2, 0, wait, 60, route, -1, 0)
                assert prior[0] == 0
            status, _, _, net, nav, dollars, records, notes = enact(
                *arguments, opening, amount, lag // 60, reset, int(action == 10), wait, 60, route, -1, 0
            )
            assert status == 0 and np.isfinite(net).all()
            roll = np.r_[opening, nav]
            gain = net.sum()
            cost = dollars[:, 1].sum()
            funding = dollars[:, 2].sum()
            closes = dollars[:, 3].sum()
            primary = original if control is None else control
            if rule == 0:
                check = np.subtract(
                    [gain, cost, funding], [primary.期末 - primary.期初, primary.执行支出, primary.资金费]
                )
                assert abs(check).max() < 1.0e-6
                tests.append([amount, lag, base, action, wait, *check])
            h1 = int(src.clock.searchsorted(timestamp("2025-10-10T22:00:00Z")))
            late = net[h1 : h1 + 2].sum()
            major.append(
                [
                    rule,
                    amount,
                    lag,
                    base,
                    action,
                    wait,
                    opening,
                    gain,
                    gain - (primary.期末 - primary.期初),
                    cost,
                    funding,
                    closes,
                    late,
                    net[h1 : h1 + 24].sum(),
                    100.0 * np.nanmax(1.0 - roll / np.fmax.accumulate(roll)),
                    notes[:, 8].sum(),
                    np.sum(
                        np.abs(records[h1 : h1 + 2, :, 1] - records[h1 - 1 : h1 + 1, :, 1])
                        * src.hour[h1 : h1 + 2, :, 0]
                    ),
                ]
            )
    x = view_at(WINDOW, 0.0)
    seq = np.array([np.argsort(x.symbols[s]) for s, _ in x.spans])
    for config, raw in SMALL_REFERENCE.items():
        minute, fee, lag = config
        options = settings((2, 24, minute, fee, lag))
        initial = raw.期初
        sign = WEIGHTS[2025, 0, 56][52]
        result = run(
            x.clock,
            x.spans,
            x.lot,
            x.hour,
            feed,
            PRICES[WINDOW],
            sign,
            STORAGE[WINDOW][4][8],
            np.ones_like(sign, dtype=np.bool_),
            seq,
            options,
            initial,
            -1,
            initial,
            False,
            True,
        )
        status, _, final, _, _, path, _, orders = result
        contributing = (orders[:, 0] >= timestamp("2025-10-10")) & (orders[:, 0] < timestamp("2025-10-12"))
        assert not status
        small.append(
            [
                rule,
                minute,
                fee,
                lag,
                final,
                raw.期末,
                final - raw.期末,
                int(contributing.sum()),
                100.0 * np.nanmax(1.0 - path / np.fmax.accumulate(path)),
            ]
        )
    return major, tests, small


def main(n):
    early = time.time()
    setup()
    methods = list(range(len(PLAN["成交口径"])))
    results = {0: evaluate(0)}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        wait = {pool.submit(evaluate, k): k for k in methods[1:]}
        for f in as_completed(wait):
            results[wait[f]] = f.result()
    main, tests, current = ([r for k in methods for r in results[k][i]] for i in range(3))
    assert len(main) == 260 and len(tests) == 52 and len(current) == 60
    assert max(abs(r[6]) for r in current if r[0] == 0) < 1.0e-6
    header = "口径 账户 进场延迟 确认 措施 等待 期初 净差 与记录差 支出 资金费 成交分钟 两小时 次日同期 回撤 买回 调仓名义"
    files = {}
    DEST.mkdir(exist_ok=True, parents=True)
    for label, columns, items in [
        ("month", header, main),
        ("same", "金额 延迟 确认 措施 等待 结果差 支出差 资金费差", tests),
        ("budget", "口径 时点 高费 延迟 新余额 原余额 差额 同期交易 回撤", current),
    ]:
        assert all(len(r) == len(columns.split()) for r in items)
        f = DEST / (label + ".csv")
        write_csv(f, columns.split(), items)
        files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(registered=KEY, program=digest(Path(__file__)), tables=files, elapsed=time.time() - early),
    )
    print("核验完毕", len(main), len(tests), len(current), time.time() - early)


if __name__ == "__main__":
    main(int(sys.argv[1]))
