from __future__ import annotations
from pathlib import Path
import time
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim import book_receipt
from pressure_restart_check import confirm
from pressure_restart_bars import ROOT, BASE, END, NAMES, prices, PREV, KEY, RULE
from pressure_six_paper import (
    depth_fill,
    initial,
    market,
    settle_hour,
    adjusted,
    EXECUTIONS,
    SPEC,
    summarize,
    validate,
    witness,
    register,
    observed_depth,
    funding,
    history,
)
from pressure_six_fills import ELEMENTS, checkpoint

LATE = Path("evaluations/live/late-checks/original-hour")


def book(t, inputs, ref):
    f = ROOT / "events" / str(t) / "market.json"
    market_snapshot = read(f)
    assert market_snapshot["plan"] == ref
    assert market_snapshot["source"] == digest(Path(__file__).with_name("pressure_restart_capture.py"))
    assert market_snapshot["boundary"] == t and set(market_snapshot["entries"]) == set(NAMES)
    books = []
    times = []
    available = []
    level = []
    for j, name in enumerate(NAMES):
        record = market_snapshot["entries"][name]
        book_receipt.validate(record, t, name, record["time"])
        book = record["book"]
        assert int(book["E"]) >= t * 1000 and (t + 5) * 1000 <= record["time"] < (t + 90) * 1000
        rules = record["rules"]
        specs = [rules[k] for k in ("step", "minimum", "notional")]
        np.testing.assert_allclose(specs, inputs["lot"][:, j], rtol=0.0, atol=1.0e-9)
        books.append(book)
        times.append(record["time"] - t * 1000)
        available.append([sum(float(v[1]) for v in book[side]) for side in ["bids", "asks"]])
        level.append((float(book["bids"][0][0]) + float(book["asks"][0][0])) / 2.0)
    return books, np.asarray(times), np.array(available), np.array(level), digest(f)


def payments(t, primary):
    archive = ROOT / "events" / str(t) / "funding.json"
    item = read(archive)
    assert item["boundary"] == t
    result = {}
    for symbol, ms, rate, mark in item["rows"]:
        assert symbol not in result and symbol in NAMES and mark > 0.0 and t * 1000 <= ms < (t + 60) * 1000
        result[symbol] = rate * mark
    assert sorted(result) == sorted(primary["due"])
    actual = np.asarray([result.get(s, 0.0) for s in NAMES])
    assert np.isfinite(actual).all()
    return actual, digest(archive)


def observation(t):
    if t == PREV:
        token = register(False)
        assert token == RULE["前次"]
        weights, base, inputs, ref = witness(t, token, False)
        rates, costs = funding(t)
        return weights, base, inputs, ref, observed_depth(t, inputs), rates, costs, history(t)[-1, :, 3]
    base, inputs, ref = confirm(t, False)
    rates, costs = payments(t, base)
    return base["targets"], base, inputs, ref, book(t, inputs, ref), rates, costs, prices(t)[-1, :, 3]


def calculate(t, books, provisional):
    portfolio, primary, row, ref, depth, rates, financing, prior = observation(t)
    if provisional:
        tape = None
        mid = depth[3]
        frame = np.column_stack((mid, mid, rates, row["volume"], row["tick"], np.ones(20), prior))
    else:
        tape = prices(BASE - 3600)[:60] if t == PREV else prices(t + 3600)
        frame = market(t, row, tape, prior, rates)
    safety = primary["safety"]["8"]
    coins = []
    hours = []
    for lag in (0,) if provisional else EXECUTIONS:
        cap = np.asarray(primary["capacities"][str(lag or 180)])
        for invest in SPEC["复投"]:
            control = None
            for code, scale, threshold, paired, label in SPEC["模型"]:
                key = (code, lag, invest)
                prev = books.get(key, initial())
                weights = np.array(portfolio[str(code)])
                if paired:
                    reference = frame[:, 0] if lag else depth[3]
                    capital = 0.98 * (prev.cash if invest else min(prev.cash, 10000.0))
                    weights = adjusted(
                        np.array(portfolio["13"]),
                        weights,
                        prev.held,
                        reference,
                        capital,
                        cap,
                        paired,
                        np.zeros(5),
                    )
                order = dict(
                    due=True, threshold=threshold, weights=weights, lag=lag or 180, safety=8, reinvest=invest
                )
                if lag:
                    result, data = settle_hour(t, prev, order, frame, row, cap, safety, tape)
                else:
                    result, data = depth_fill(t, prev, order, frame, row, cap, safety, depth)
                assert data.shape == (20, 24) and np.isfinite(data).all()
                books[key] = result
                if code == 13:
                    control = data
                assert control is not None
                base = books[13, lag, invest]
                np.testing.assert_allclose(data[:, 9:15].sum(1), data[:, 15], rtol=0.0, atol=1.0e-8)
                np.testing.assert_allclose(prev.held, data[:, 0], rtol=0.0, atol=1.0e-8)
                amount = data[:, 15].sum()
                increment = amount - control[:, 15].sum()
                assert abs(result.cash - prev.cash - amount) < 1.0e-7
                assert abs(result.reserve.sum() - data[:, 16].sum()) < 1.0e-7
                moved = abs(data[:, 5] - control[:, 5]) > row["lot"][0] * 1.0e-7
                changed = abs(data[:, 4] - control[:, 4]) > row["lot"][0] * 1.0e-7
                header = [t, *key]
                price_times = np.where(lag, 0.0, depth[1])
                traded_cash = data[:, 5] * data[:, 7] - data[:, 10] - data[:, 11]
                turnover = abs(traded_cash)
                np.testing.assert_allclose(data[:, 12], -turnover * 0.00075, atol=1.0e-8, rtol=0.0)
                ledger = (
                    result.held * frame[:, 1]
                    - prev.held * frame[:, 6]
                    - traded_cash
                    + data[:, 12]
                    + data[:, 13]
                    + prev.reserve
                    - result.reserve
                )
                np.testing.assert_allclose(data[:, 15], ledger, atol=1.0e-8, rtol=0.0)
                for j, name in enumerate(NAMES):
                    coins.append(
                        [
                            *header,
                            name,
                            weights[j],
                            *data[j],
                            control[j, 15],
                            data[j, 15] - control[j, 15],
                            int(moved[j]),
                            int(changed[j]),
                            price_times[j],
                            turnover[j],
                        ]
                    )
                hours.append(
                    [
                        *header,
                        prev.cash,
                        result.cash,
                        amount,
                        increment,
                        result.cash - 10000.0,
                        result.cash - base.cash,
                        *data[:, 9:15].sum(0),
                        int(moved.sum()),
                        int(changed.sum()),
                        int(data[:, 19].sum()),
                        int(data[:, 20].sum()),
                        int(data[:, 18].sum()),
                        data[:, 17].sum(),
                        (data[:, 4] * data[:, 8]).sum(),
                        turnover.sum(),
                        data[:, 16].sum(),
                    ]
                )

    mark = dict(seal=ref, day=t, market=depth[4], funding=financing)
    if not provisional:
        close = BASE - 3600 if t == PREV else t + 3600
        f = ROOT / "bars" / str(close) / "verified.json"
        mark.update(tape=digest(f), capture=read(f)["captured"])
    return hours, coins, mark


def mapped(items):
    return {
        (row[1], row[3], row[4]): {k: float(row[6 + v]) for k, v in ELEMENTS.items()}
        for row in items
        if not row[2]
    }


def verify_fill(t, coins):
    if t == PREV:
        sealed, ref = checkpoint(t, RULE["前次"], False)
        previous = {(v["code"], v["reinvest"], v["symbol"]): v["observation"] for v in sealed}
    else:
        f = ROOT / "fills" / f"{t}.json"
        item = read(f)
        assert item["t"] == t and t * 1000 < item["registered"] < (t + 900) * 1000 and item["key"] == KEY
        assert item["source"] == digest(Path(__file__))
        previous = {(a, b, c): amount for a, b, c, amount in item["rows"]}
        ref = digest(f)
    now = mapped(coins)
    assert len(previous) == len(now) == 200 and set(previous) == set(now)
    error = max(abs(now[n][x] - previous[n][x]) for n in now for x in ELEMENTS)
    assert error < 1.0e-7, error
    return ref, float(error)


def restore(t):
    start = PREV if t == PREV + 3600 else BASE
    assert start <= t and t % 3600 == 0
    wallets = {}
    hours = []
    positions = []
    refs = []
    for current in range(start, t, 3600):
        header, ledger, evidence = calculate(current, wallets, False)
        mark, error = verify_fill(current, ledger)
        refs.append(dict(**evidence, orders=mark, discrepancy=error))
        hours.extend(header)
        positions.extend(ledger)
    return wallets, hours, positions, refs


def early(t, issue):
    assert BASE <= t < END
    wallets, _, _, links = restore(t)
    _, entries, ref = calculate(t, wallets, True)
    f = ROOT / "fills" / f"{t}.json"
    claims = mapped(entries)
    rows = [[*k, claims[k]] for k in sorted(claims)]
    if issue and not f.exists():
        now = time.time_ns() // 1000000
        assert t * 1000 < now < (t + 900) * 1000
        frozen(
            f,
            dict(
                t=t,
                key=KEY,
                rows=rows,
                proof=ref,
                previous=links,
                source=digest(Path(__file__)),
                registered=now,
            ),
        )
    assert read(f)["proof"] == ref
    assert len(entries) == 200
    marker, error = verify_fill(t, entries)
    print("成交快照", utc(t), marker, error)
    print(
        [
            (k[2], round(v["成交量"], 6), round(v["成交参考价"], 9))
            for k, v in claims.items()
            if k[0] == 52 and not k[1] and v["成交"]
        ]
    )


def grade(t, issue):
    late = t == PREV + 3600
    assert late or BASE < t <= END
    assert time.time() >= t
    _, hours, coins, refs = restore(t)
    steps = len(refs)
    rows = summarize(hours, coins, steps)
    folder = LATE if late else ROOT / "outcomes" / str(t)
    report = folder / "receipt.json"
    fact = dict(
        ends=t,
        plan=KEY,
        after_gap=late,
        references=refs,
        source=digest(Path(__file__)),
        previous_trial=RULE["前次"],
    )
    if issue and not report.exists():
        folder.mkdir(parents=True, exist_ok=True)
        certificates = validate(folder, rows, True)
        frozen(report, dict(**fact, tables=certificates))
    assert read(report) == dict(**fact, tables=validate(folder, rows, False))
    print(
        "分钟回放" if late else "事前模拟", utc(t), steps, digest(report), max(x["discrepancy"] for x in refs)
    )
    print(
        [
            (row[0], row[1], round(row[5], 4), round(row[6], 4))
            for row in rows["summary"]
            if row[0] in (13, 52, 105) and not row[2]
        ]
    )


if __name__ == "__main__":
    mode, when = sys.argv[1:]
    if mode == "early":
        early(int(when), True)
    elif mode == "grade":
        grade(int(when), True)
    else:
        raise ValueError(mode)
