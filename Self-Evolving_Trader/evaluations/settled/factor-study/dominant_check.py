from __future__ import annotations
import csv, math, sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.position_signals import load
from sim.participant_weights import priorities
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges, sample
from earlier_model import verify
from tape_correction import selected, prices as early_prices
from minute_table import OUT
from reviewed_prices import restored
from neutral_complete import DB
from assemble import ARCHIVE
from weekly_ordered import trace_schedule
from indexed_execution import Indexed
from matched_fills import Shortfall
from iteration_study import LOC

HOME = OUT / "dominant-asset"
PLANS = OUT / "dominant-asset.json"
EXCLUDE = read(PLANS)["cohorts"]
DESIGNS = ("原有", "留现金", "重新选币")
PROGRAMS = {
    "positions-6h": (6, True, 0.0),
    "positions-12h": (12, True, 0.0),
    "positions-24h": (24, True, 0.0),
    "relative-ratio-buffer": (6, True, 0.25),
    "global-accounts": (6, False, 0.0),
    "global-accounts-buffer": (6, False, 0.25),
}
PILOT = "16a7ee939c3e37837aca58a3071a74dd752fa3a840a9008ec6552ce6b43f9dcc"
STORE = Path("evaluations/live")


def approved_model(name):
    parent = STORE / ("disparity" if name.startswith("positions") else "participation")
    meta = read(parent / "trial.json")
    model = parent / name / "model.json"
    assert digest(model) == meta["versions"][name]
    result = read(model)
    check = read(LOC / "rate/model.json")
    assert result["capital"] == 10000 and not result["reinvest"] and result["lag_hours"] == 1
    assert result["spec"]["members"][0]["stride"] == PROGRAMS[name][0]
    assert result["scenario"] == check["scenario"] and result["threshold"] == check["threshold"]
    return result


def compile_grid(x, y, view, initial, phase, model, options, omit, choice):
    period, large, retention = options
    matrix = np.zeros_like(view.panel.close)
    active = np.zeros(len(matrix) - initial, dtype=bool)
    universe = np.array(view.panel.symbols)
    eligible = universe != omit if choice == "重新选币" else np.ones(len(universe), bool)
    previous = np.zeros(int(eligible.sum()))
    rows = []
    for k in range(phase, len(active), period):
        step = k + initial
        i = step - 1 - model["lag_hours"]
        assert view.panel.time[i] == view.panel.time[step] - 7200
        missing = ~np.isfinite(y[i])
        if large:
            missing |= ~np.isfinite(x[i])
        required = missing | ~view.live[i]
        if required.any():
            rows.append(
                [
                    utc(view.panel.time[step]),
                    ",".join(view.panel.symbols[j] for j in np.flatnonzero(required)),
                ]
            )
            continue
        w = priorities(
            np.exp(x[i, eligible]) if large else np.ones_like(previous),
            np.exp(y[i, eligible]),
            large,
            previous,
            retention,
        )
        if w.sum() != 0 or not np.isclose(abs(w).sum(), 1.0):
            raise ValueError("信号未给出完整名单")
        if large and not retention:
            order = np.argsort(x[i] - y[i], kind="stable")
            assert (w[order[:4]] == -0.125).all() and (w[order[-4:]] == 0.125).all()
        matrix[i, eligible] = w
        if choice == "留现金":
            matrix[i, universe == omit] = 0.0
        previous = w
        active[k] = True
    return matrix, active, rows


def measure(task):
    year, choice = task
    name = "relative-ratio-buffer"
    omitted_symbol = EXCLUDE[str(year)]
    controls = PROGRAMS[name]
    model = approved_model(name)
    prices = early_prices if year == 2023 else restored
    roots = selected()
    stop = min(timestamp(f"{year + 1}-01-01"), timestamp("2026-12-25"))
    start = timestamp(f"{year}-01-01")
    tape = (
        DB
        if year == 2026
        else OUT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    periods = []
    for a, b in month_edges(start, stop):
        v, n = sample(roots[year], "20", a, b)
        old = load(ARCHIVE, v.panel).entries
        new = load(tape, v.panel).entries
        both = np.isfinite(old) & np.isfinite(new)
        np.testing.assert_array_equal(old[both], new[both])
        obs = np.where(np.isfinite(new), new, old)
        periods.append((a, b, v, n, obs[:, :, 3], obs[:, :, 4]))
    rows, asset_rows, daily, omitted, unfinished = [], [], [], [], []
    for phase in range(controls[0]):
        targets = []
        incomplete = 0
        for a, b, v, n, x, y in periods:
            values, active, missing = compile_grid(x, y, v, n, phase, model, controls, omitted_symbol, choice)
            omitted.extend([year, choice, phase, *r] for r in missing)
            incomplete += len(missing)
            targets.append((a, b, v, n, values, active))
        for delay in (0, 60, 180):
            info = [year, choice, phase, delay]
            engine = Indexed(delay, model["scenario"]["costs"], prices)
            changes = []
            income = defaultdict(float)
            balance = model["capital"]
            total = 0.0
            paid = 0.0
            nominal = 0.0
            use = 0.0
            attempts = 0
            try:
                for a, b, v, n, values, active in targets:
                    ledger, trades, assets = trace_schedule(
                        v, model, a, b, values, active, engine, phase, balance
                    )
                    assert len(ledger) == (b - a) // 3600
                    balance = ledger[-1][2]
                    changes.extend(row[1] for row in ledger)
                    total += math.fsum(r[4] for r in trades)
                    paid += math.fsum(r[5] for r in ledger)
                    nominal += math.fsum(abs(r[2] * r[3]) for r in trades)
                    use += math.fsum(r[3] for r in ledger)
                    attempts += int(active.sum())
                    for s, vv in assets.items():
                        income[s] += vv
            except Shortfall as e:
                unfinished.append([*info, str(e)])
                continue
            net = np.array(changes)
            day = net.reshape(-1, 24).sum(1)
            assert (
                len(net) * 3600 == stop - start
                and abs(math.fsum(income.values()) - net.sum()) < 1.0e-6
                and abs(net.sum() + 10000.0 - balance) < 1.0e-6
            )
            value = 10000.0 + np.r_[0.0, net.cumsum()]
            dd = 100 * (1 - value / np.maximum.accumulate(value))
            shortfall = math.fsum(abs(x[3] - x[4]) * x[6] for x in engine.messages)
            assert engine.tally["estimated"] == 0
            rows.append(
                [
                    *info,
                    len(net),
                    net.mean(),
                    net.sum(),
                    dd.max(),
                    day.min(),
                    net.min(),
                    total,
                    paid,
                    nominal,
                    use / len(net),
                    len(engine.records),
                    engine.tally["部分"],
                    engine.tally["未成交"],
                    shortfall,
                    attempts,
                    incomplete,
                    engine.tally["expired"],
                    max(x[4] for x in engine.closing),
                ]
            )
            asset_rows.extend([*info, s, v] for s, v in income.items())
            daily.append(day)
    if choice != "原有":
        assert all(abs(row[-1]) < 1.0e-6 for row in asset_rows if row[-2] == omitted_symbol)
    print(year, choice, len(rows), len(unfinished), len(omitted), flush=True)
    return rows, asset_rows, daily, omitted, unfinished


def run(year):
    assert digest(PLANS) == PILOT and all(digest(OUT / n) == v for n, v in read(PLANS)["sources"].items())
    assert year in (2023, 2024, 2025, 2026)
    identity = verify()
    tasks = [(year, case) for case in DESIGNS]
    folder = HOME / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as ex:
        current = list(ex.map(measure, tasks))
    records, assets, daily, omitted, missing = [sum([item[k] for item in current], []) for k in range(5)]
    assert len(records) + len(missing) == 54
    fields = ["年", "对照", "起点", "延迟"]
    files = {}
    for key, header, rows in [
        (
            "annual",
            fields
            + [
                "小时",
                "每小时净收益",
                "净收益",
                "最大回撤",
                "最差日",
                "最差小时",
                "交易成本",
                "资金费净支出",
                "调仓额",
                "平均持仓",
                "成交数",
                "部分成交",
                "未成交",
                "未成交额",
                "如期调仓",
                "因数据不全暂停",
                "到期",
                "最长平仓秒",
            ],
            records,
        ),
        ("coins", fields + ["合约", "净收益"], assets),
        ("unavailable", fields[:3] + ["时间", "合约"], omitted),
        ("failed", fields + ["失败原因"], missing),
    ]:
        f = folder / (key + ".csv")
        write_csv(f, header, rows)
        files[f.name] = digest(f)
    np.savez_compressed(folder / "pnl.npz", values=np.stack(daily))
    files["pnl.npz"] = digest(folder / "pnl.npz")
    frozen(
        folder / "proof.json",
        dict(rule=PILOT, root=identity, files=files, size=len(records), failures=len(missing)),
    )
    print(year, len(records), len(missing), len(omitted))


if __name__ == "__main__":
    for year in [2023, 2024, 2025, 2026]:
        run(year)
