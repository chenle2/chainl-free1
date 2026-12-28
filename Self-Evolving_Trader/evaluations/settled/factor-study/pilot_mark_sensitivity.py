from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from pilot_start_dates import initialize, portion, DATA, DEST as PRIOR
from pilot_leverage_engine import run
from pilot_capped import settings
from pilot_missing_prices import KEY, PLAN, DEST, SPEC, BEGIN
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import tab

EXPECTED = {}
BOUNDS = {}
BASELINE = SPEC["时间"][0]


def load():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    proof = read(DEST / "source.json")
    assert proof["plan"] == KEY and proof["script"] == digest(
        Path(__file__).with_name("pilot_missing_prices.py")
    )
    assert all(digest(DEST / f) == h for f, h in proof["raw"].items())
    assert proof["sheet"] == digest(DEST / "quotes.csv")
    prices = tab(DEST / "quotes.csv")
    for r in prices[(prices.类别 == "mark") & (prices.周期 == 5) & (prices.开始 == BEGIN)].itertuples():
        BOUNDS[r.合约] = r.低, r.高, int(r.到期)
    assert len(BOUNDS) == 17
    assert digest(PRIOR / "paths.csv") == read(PRIOR / "proof.json")["files"]["paths.csv"]
    for r in tab(PRIOR / "paths.csv").itertuples():
        if r.逐仓倍数 == 1 and r.四年:
            EXPECTED[r.名义倍数, r.进场分钟, r.高费用, r.退出等待, r.递补] = (
                r.净收益,
                r.回撤,
                r.最大日损,
                r.开仓,
                r.手续费,
                r.资金费,
            )
    initialize()


def discover(args, options, state, scale):
    levels = np.zeros(20)
    result = run(*args, options, *state, True, 1, scale, levels, True)
    assert not result[0]
    events = result[-1]
    at = (BASELINE - int(args[0][0])) // 60
    h, m = divmod(at, 60)
    marks = args[5][h, m]
    names = DATA[2024, 0].symbols[DATA[2024, 0].spans[7, 0]]
    outcome = []
    for j, name in enumerate(names):
        prior = events[(events[:, 0] <= BASELINE) & (events[:, 1] == j)]
        qty = prior[:, 3].sum()
        if abs(qty) < 1.0e-7 or np.isfinite(marks[j, 3]):
            continue
        opening = prior[prior[:, 2] == 0.0][-1]
        assert abs(opening[3] - qty) < 1.0e-7
        low, high, until = BOUNDS[name]
        bound = low if qty > 0 else high
        stop = opening[6]
        close = events[(events[:, 0] > BASELINE) & (events[:, 1] == j)][0]
        outcome.append(
            [j, name, int(opening[0]), qty, opening[4], stop, bound, until, int(close[0]), close[4]]
        )
    return outcome, h, m


def inspect(args, options, state, scale, scenario):
    info, h, m = discover(args, options, state, scale)
    if not scenario or not info:
        return args, info
    rows = list(args)
    rows[5] = rows[5].copy()
    if scenario == 3:
        rows[4] = rows[4].copy()
    for j, _, _, qty, _, stop, bound, _, _, _ in info:
        surrogate = bound if scenario == 1 else stop
        for p in range(m, m + 2):
            if np.isfinite(rows[5][h, p, j, 3]):
                continue
            rows[5][h, p, j, :] = surrogate
        if scenario == 3:
            row = rows[4][h, m + int(options[11]), j]
            side = int(qty < 0.0)
            extreme = stop * (1.05 if side else 0.95)
            row[3 + side] = extreme * row[1 + side]
    return tuple(rows), info


def path(job):
    scale, delay, cost, wait, alt, scenario = job
    options = settings((2, 24, delay, cost, wait))
    state = (80.0, -1, 80.0, False)
    records = [np.array([80.0])]
    fees = carry = trades = maximum = missing = 0.0
    matches = []
    rows = []
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = [0.005, 0.01, 0.025, 0.05, 0.1]
    for y in range(2023, 2027):
        k = (y, alt if y == 2026 else 0)
        spans = [(0, 7), (7, 8), (8, 12)] if y == 2024 else [(0, 12)]
        for left, right in spans:
            args = portion(k, left, right)
            subject = y == 2024 and left == 7
            if subject:
                args, tracked = inspect(args, options, state, scale, scenario)
            fail, _, final, pnl, account, nav, counts, events = run(
                *args, options, *state, subject, 1, scale, levels, True
            )
            assert not fail and np.nanmin(nav) > 0.0 and abs(final - state[0] - pnl.sum()) < 1.0e-6
            assert abs(final - account[-1, 13]) < 1.0e-6
            records.append(nav)
            fees += account[:, 2].sum()
            carry += account[:, 3].sum()
            trades += account[:, 7].sum()
            missing += counts[6]
            maximum = max(maximum, float(account[:, 9].max()))
            if subject:
                for item in tracked:
                    seq = events[(events[:, 0] > BASELINE) & (events[:, 1] == item[0])]
                    first = seq[0]
                    assert scenario < 2 or first[2] == 2.0
                    if scenario == 3:
                        assert abs(first[4] / item[5] - 1.0) >= 0.049999
                    matches.append([*job, *item[1:], int(first[0]), first[4], int(first[2]), first[8]])
                for e in events[events[:, 0] >= BASELINE]:
                    names = DATA[k].symbols[DATA[k].spans[left, 0]]
                    rows.append([*job, names[int(e[1])], int(e[0]), int(e[2]), e[3], e[4], e[5], e[8]])
            state = (final, int(account[-1, 14]), account[-1, 15], bool(account[-1, 10]))
    curve = np.concatenate(records)
    assert len(curve) == 34896 * 60 + 1
    at = (BASELINE - int(DATA[2023, 0].clock[0])) // 60
    profile = [
        state[0] - 80.0,
        100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve)),
        maximum,
        trades,
        fees,
        carry,
    ]
    error = np.subtract(profile, EXPECTED[job[:-1]])
    if not scenario:
        assert max(abs(error)) < 1.0e-6
    return (
        [
            *job,
            *profile,
            *error,
            missing,
            levels[18],
            len(matches),
            *[curve[at + d] - curve[at] for d in [60, 360, 1440, 10080]],
        ],
        matches,
        rows,
    )


def main(n):
    t = time.monotonic()
    load()
    jobs = [
        (scale, *env, alt, scenario)
        for scale in SPEC["倍数"]
        for env in SPEC["环境"]
        for alt in (0, 1)
        for scenario in range(4)
    ]
    print("核对归档", path(jobs[0])[1], flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        all_rows = list(pool.map(path, jobs))
    summary = [r[0] for r in all_rows]
    trade = [m for r in all_rows for m in r[1]]
    events = [m for r in all_rows for m in r[2]]
    base = "名义倍数 进场分钟 高费用 退出等待 递补 情形 "
    profiles = (
        base
        + "净收益 回撤 最大日损 开仓 手续费 资金费 净差 回撤差 日损差 开仓差 费用差 资金费差 缺失分钟 压力050 受影响 一小时 六小时 一日 七日"
    )
    frames = base + "合约 开仓时刻 数量 开仓价 止损 边界 参考到期 旧退出 旧价格 新退出 新价格 类型 退出损益"
    files = {}
    for name, cols, records in [
        ("paths", profiles, summary),
        ("matches", frames, trade),
        ("orders", base + "合约 时间 类型 数量 价格 成本 实现金额", events),
    ]:
        assert all(len(r) == len(cols.split()) for r in records)
        f = DEST / (name + ".csv")
        write_csv(f, cols.split(), records)
        files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            raw=digest(DEST / "source.json"),
            files=files,
            duration=time.monotonic() - t,
        ),
    )
    print("持仓风险复算", len(summary), len(trade), len(events), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
