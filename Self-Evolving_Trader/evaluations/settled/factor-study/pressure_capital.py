from __future__ import annotations
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_short import short_month
from pressure_spreads import tables
from pressure_factors import tilt, signals
from pressure_position import by_side, overlap
from pressure_imbalance import calculate
from pressure_risk import risk_data, protect
from pressure_inputs import load_data
from pressure_engine import run_year, FailedFill

PLAN = HOME / "capital-01.json"
KEY = "33b5a9cf3d20e0d2920efeffb324b19d0ba919ed0e72b3b2aee4f1314f15ecd6"
SPEC = read(PLAN)["design"]
CHOICES = SPEC["策略"]
LIMIT = [0.005, 0.005, 0.005, 0.01, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.02, 0.01, 0.01, 0.02]
OUT = HOME / "capital-01"
DATA = {}
CACHE = {}


def rules(raw, series, spot):
    steady = short_month(raw)[15]
    z = signals(series, len(raw))
    crowd = overlap(z)[3]
    active = risk_data(series, len(raw), raw)[1]
    cash = calculate(series, spot, len(raw))

    def model(a, b, c):
        current = tilt(steady, crowd * a + z[5] * b - z[17] * c, 1.0)
        return protect(current, active, "仅多头", 0.5, True)

    def decrease(w, score):
        return by_side(w, -cash[7], "多头", score)

    modest = by_side(steady, crowd, "多头", 0.25)
    standard = model(0.5, 0.5, 0.5)
    conservative = model(0.5, 0.75, 0.25)
    mixed = model(0.75, 0.75, 0.5)
    safety = decrease(conservative, 0.125)
    strong = decrease(conservative, 0.375)
    return np.stack(
        (
            raw,
            steady,
            modest,
            steady,
            standard,
            tilt(standard, -cash[6], 0.125),
            decrease(standard, 0.125),
            decrease(standard, 0.25),
            safety,
            strong,
            decrease(mixed, 0.375),
            0.25 * standard + 0.75 * strong,
            0.25 * modest + 0.75 * strong,
            0.25 * standard + 0.75 * safety,
        )
    )


def historical(y, o, p):
    sources = {}
    for index, (tag, version) in enumerate(CHOICES):
        sources.setdefault(tag, []).append((index, version))
    out = {}
    for tag, entries in sources.items():
        folder = HOME / tag / f"{y}-{o}-{p}"
        ref = read(folder / "verified.json")
        assert digest(folder / "verified.json") == read(HOME / tag / "receipts.json")["receipts"][folder.name]
        table = tab(folder / "accounts.csv")
        assert (
            digest(folder / "accounts.csv") == ref["files"]["accounts.csv"]
            and digest(folder / "hourly.npz") == ref["files"]["hourly.npz"]
        )
        with np.load(folder / "hourly.npz", allow_pickle=False) as z:
            item = z["net"]
        for idx, version in entries:
            for i, row in table[table.版本 == version].iterrows():
                out[idx, int(row.复投), int(row.延迟)] = item[i].copy(), row.成交数, row.交易成本
    assert len(out) == 4 * len(CHOICES)
    return out


def compute(y, o, index, phase, lag, cash, cap, reinvest):
    data, w = DATA[y, o]
    on = np.arange(len(data.clock)) % 6 == phase
    inputs = [cash, cap, int(reinvest), 7.5, 2.0, 4.0, 0.05, LIMIT[index]]
    return run_year(data, w[index], on, lag, inputs, False)[:2]


def batch(job):
    p, first, last = job
    checks = []
    approaches = []
    fails = []
    gains = []
    snippets = []
    sources = CACHE[p]
    for index in range(first, last):
        tag, version = CHOICES[index]
        for lag in (180, 600):
            for invest, cap in [(0, v) for v in SPEC["仓位上限"]] + [(1, 10000)]:
                prefix = [index, tag, version, p, lag, invest, cap]

                totals = {}
                carried = 10000.0
                before_alt = 10000.0
                for y, o in CASES:
                    if o:
                        carried = before_alt
                    if y == 2026 and o == 0:
                        before_alt = carried
                    for keep in (0, 1):
                        original = carried if keep else 10000.0
                        order = [*prefix, y, o, keep]
                        if original is None:
                            fails.append([*order, "上一年度不能平仓"])
                            continue
                        try:
                            if keep and original == 10000.0 and (y, o, 0) in totals:
                                stats, curve = totals[y, o, 0]
                            else:
                                stats, curve = compute(y, o, index, p, lag, original, cap, invest)
                        except FailedFill as exc:
                            if cap == 10000 and not keep:
                                raise
                            if keep:
                                carried = None
                            fails.append([*order, str(exc)])
                            continue
                        totals[y, o, keep] = (stats, curve)
                        if not keep and cap == 10000:
                            old, num, charge = sources[y, o][index, invest, lag]
                            np.testing.assert_allclose(curve, old, rtol=0.0, atol=1.0e-6)
                            assert stats[10] == num and abs(charge - stats[7]) <= 1e-6
                            checks.append(
                                [
                                    *order,
                                    len(curve),
                                    int(num),
                                    float(abs(curve - old).max()),
                                    abs(charge - stats[7]),
                                ]
                            )
                        if keep:
                            carried = original + curve.sum()
                        approaches.append([*order, original, *stats[:16]])
                for flag in (0, 1):
                    for replacement in (0, 1):
                        exists = [(y, int(y == 2026 and replacement), flag) for y in range(2023, 2027)]
                        if any(k not in totals for k in exists):
                            continue
                        curve = np.concatenate([totals[k][1] for k in exists])
                        assert len(curve) == 34896
                        day = curve.reshape(-1, 24).sum(1)
                        if flag:
                            nav = 10000.0 + np.r_[0.0, curve.cumsum()]
                            drawdown = 100 * (1.0 - nav / np.maximum.accumulate(nav)).max()
                            minimum = nav.min()
                        else:
                            drawdown = max(totals[k][0][3] for k in exists)
                            minimum = 10000.0 + min(
                                min(0.0, float(totals[k][1].cumsum().min())) for k in exists
                            )
                        normal = np.mean(np.sort(day)[: int(np.ceil(0.05 * len(day)))])
                        mean_gross = sum(totals[k][0][9] * len(totals[k][1]) for k in exists) / len(curve)
                        contributions = [sum(totals[k][0][i] for k in exists) for i in (7, 8, 10, 11, 12, 15)]
                        exposures = max(totals[k][0][14] for k in exists)
                        gains.append(
                            [
                                *prefix,
                                replacement,
                                flag,
                                curve.mean(),
                                curve.sum(),
                                drawdown,
                                day.min(),
                                curve.min(),
                                minimum,
                                normal,
                                mean_gross,
                                exposures,
                                *contributions,
                            ]
                        )
                        snippets.append(day)
    return checks, approaches, fails, gains, np.stack(snippets) if snippets else None


def main(n):
    started = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    for y, o in CASES:
        source = load_data(y, o, True)
        spot = tables(source)[2]
        w = np.concatenate(
            [
                rules(source.targets[a:b, 0], source.series[i], spot[i])
                for i, (a, b) in enumerate(source.spans)
            ],
            axis=1,
        )
        DATA[y, o] = source, w
    for p in range(6):
        CACHE[p] = {k: historical(*k, p) for k in CASES}
    print("输入校验秒", time.time() - started, flush=True)
    jobs = [(p, i, min(i + 3, len(CHOICES))) for p in range(6) for i in range(0, len(CHOICES), 3)]
    pieces = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        todo = {pool.submit(batch, request): request for request in jobs}
        for f in as_completed(todo):
            result = f.result()
            pieces[todo[f]] = result
            print("进度", len(pieces), len(result[1]), len(result[2]), flush=True)
    ordered = [pieces[j] for j in jobs]
    refreshed, ledger, failure, total = ([r for part in ordered for r in part[i]] for i in range(4))
    assert len(refreshed) == len(CHOICES) * 120 and len(ledger) + len(failure) == len(CHOICES) * 600
    daily = np.vstack([q[4] for q in ordered if q[4] is not None])
    assert len(total) == len(daily)
    OUT.mkdir(exist_ok=True, parents=True)
    files = {}
    prefix = "编号 试验 版本 起点 延迟 复投 资金上限 "
    annual = prefix + "年 递补 连续 "
    for label, head, rows in [
        ("baseline", annual + "小时 成交数 最大逐小时偏差 成本差", refreshed),
        (
            "annual",
            annual
            + "起始净值 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 成交支出 资金费 平均持仓 成交数 部分 未成交 未成交额 最大敞口比 超额小时",
            ledger,
        ),
        ("gaps", annual + "原因", failure),
        (
            "rates",
            prefix
            + "递补 连续 每小时 净收益 最大回撤 最差日 最差小时 最低净值 尾部日均 平均持仓 最大敞口比 成交支出 资金费 成交数 部分 未成交 超额小时",
            total,
        ),
    ]:
        f = OUT / (label + ".csv")
        assert all(len(r) == len(head.split()) for r in rows)
        write_csv(f, head.split(), rows)
        files[f.name] = digest(f)
    f = OUT / "daily.npz"
    np.savez_compressed(f, daily=daily)
    files[f.name] = digest(f)
    frozen(
        OUT / "verified.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            outputs=files,
            elapsed=time.time() - started,
            rows=len(ledger),
            missing=len(failure),
            controls=len(refreshed),
            profiles=len(CHOICES),
            workers=n,
        ),
    )
    print("资金复核", len(refreshed), len(ledger), len(failure), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
