from pathlib import Path
import csv
import math
import sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from sim.basket import utc, timestamp
from sim.group_ledger import read, frozen
from sim.net_rate import factors, signals, targets
from sim.position_signals import load
from sim.rate_fit import sample, month_edges
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from family_benchmark import TEMPLATE, TRIAL, costs, suites
from reserved_factors import Windowed, verify
from matched_fills import Shortfall
from weekly_ordered import trace_schedule
from pace_study import PROGRAMS, approved_model, compile_grid, early_prices, restored, selected, ARCHIVE, DB
from without_lab import POOL
from minute_table import OUT

ROOT = OUT / "family-coverage"
PLAN = "c2b46b66d0a2c544a598d8a2342300d89c5cdc162ee3d910110c8a41dadfea4b"


def participant(name):
    f = TRIAL / name / "model.json"
    assert digest(f) == read(TRIAL / "trial.json")["versions"][name]
    m = read(f)
    assert m["capital"] == 10000 and m["lag_hours"] == 1 and not m.get("reinvest") and m["threshold"] == 0.005
    if name == "rate":
        assert m["spec"]["members"][0]["stride"] == 48
    else:
        assert m == approved_model(name)
    return m


def tape(year, omit, need):
    roots = selected()
    assert year == 2026 or not omit
    if omit:
        roots[2026] = POOL
    beg = timestamp(f"{year}-01-01")
    end = min(timestamp(f"{year + 1}-01-01"), timestamp("2026-12-25"))
    d = (
        DB
        if year == 2026
        else OUT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    months = []
    for a, b in month_edges(beg, end):
        v, n = sample(roots[year], "20", a, b)
        assert n == 960 and v.panel.time[n] == a and len(v.panel.symbols) == 20
        if omit:
            assert "LABUSDT" not in v.panel.symbols
        if not need:
            months.append((a, b, v, n, None, None, factors(v.panel)))
            continue
        base = load(ARCHIVE, v.panel).entries
        later = load(d, v.panel).entries
        both = np.isfinite(base) & np.isfinite(later)
        np.testing.assert_array_equal(base[both], later[both])
        obs = np.where(np.isfinite(later), later, base)
        months.append((a, b, v, n, obs[:, :, 3], obs[:, :, 4], None))
    return months, beg, end


def control(year, omit):
    folder = OUT / "ranking-pace" / (str(year) + ("-no-lab" if omit else ""))
    proof = read(folder / "proof.json")
    assert not proof["failures"] and all(digest(folder / k) == v for k, v in proof["files"].items())
    with (folder / "annual.csv").open(encoding="utf-8-sig") as stream:
        table = list(csv.reader(stream))[1:]
    daily = np.load(folder / "pnl.npz", allow_pickle=False)["values"]
    return {(r[1], int(r[2]), int(r[3])): (daily[i], float(r[7]), int(r[14])) for i, r in enumerate(table)}


def schedule(v, n, x, y, terms, phase, name, model):
    if name != "rate":
        return compile_grid(x, y, v, n, phase, model, PROGRAMS[name])
    spec = model["spec"]
    w = signals(terms, spec["members"][0])
    live, stride = targets(terms, n + phase, 1, spec["members"], spec["stagger"])
    assert stride == 48
    active = np.zeros(len(v.panel.time) - n, dtype=bool)
    active[phase::stride] = True
    i = np.flatnonzero(active) + n - 2
    np.testing.assert_array_equal(w[i], live[i])
    return w, active, []


def run(job):
    year, omit, role = job
    names = list(PROGRAMS) if role == "direct" else ["rate"]
    months, beg, end = tape(year, omit, role == "direct")
    quote = early_prices if year == 2023 else restored
    truth = control(year, omit)
    details = []
    assets = []
    errors = []
    hourly = []
    exposure = []
    for name in names:
        config = participant(name)
        duration = config["spec"]["members"][0]["stride"]
        for phase in range(duration):
            orders = []
            skipped = 0
            for a, b, v, n, x, y, terms in months:
                weights, active, missed = schedule(v, n, x, y, terms, phase, name, config)
                assert len(missed) + active.sum() == len(range(phase, len(active), duration))
                skipped += len(missed)
                orders.append((a, b, v, weights, active))
            for tier, lags in (("regular", (0, 60, 180)), ("pressure", (180, 600))):
                rates = costs(config, tier)
                model = dict(config, scenario=dict(config["scenario"], costs=rates))
                for lag in lags:
                    key = [year, int(omit), tier, phase, name, 0, lag]
                    prices = Windowed(lag, rates, quote)
                    prices.ends = {utc(a)[:7]: b for a, b, v, w, active in orders}
                    ledger = []
                    income = defaultdict(float)
                    turnover = fees = 0.0
                    amount = 10000.0
                    try:
                        for a, b, v, w, active in orders:
                            series, fills, coins = trace_schedule(
                                v, model, a, b, w, active, prices, phase, amount
                            )
                            assert len(series) == (b - a) // 3600
                            amount = series[-1][2]
                            ledger.extend(series)
                            turnover += math.fsum(abs(r[2] * r[3]) for r in fills)
                            fees += math.fsum(r[4] for r in fills)
                            for s, q in coins.items():
                                income[s] += q
                    except Shortfall as e:
                        errors.append(
                            [*key, str(e), len(prices.records), prices.tally["部分"], prices.tally["未成交"]]
                        )
                        continue
                    assert len(ledger) == (end - beg) // 3600 and prices.tally["estimated"] == 0
                    net = np.array([r[1] for r in ledger])
                    nav = 10000 + np.r_[0.0, net.cumsum()]
                    gross = np.array([r[3] for r in ledger])
                    assert (
                        nav.min() > 0
                        and np.isfinite(nav).all()
                        and abs(math.fsum(income.values()) - net.sum()) < 1.0e-6
                    )
                    np.testing.assert_allclose([q[2] for q in ledger], nav[1:], atol=1.0e-6, rtol=0)
                    dd = 100 * max(1.0 - nav / np.maximum.accumulate(nav))
                    days = net.reshape(-1, 24).sum(1)
                    if name != "rate" and tier == "regular":
                        expected, draw, count = truth[name, phase, lag]
                        np.testing.assert_allclose(days, expected, atol=1.0e-6, rtol=0)
                        assert len(prices.records) == count and abs(draw - dd) < 1.0e-6
                    missing = math.fsum(abs(r[3] - r[4]) * r[6] for r in prices.messages)
                    paid = math.fsum(r[5] for r in ledger)
                    details.append(
                        [
                            *key,
                            1,
                            len(net),
                            net.sum(),
                            net.mean(),
                            dd,
                            net.min(),
                            days.min(),
                            turnover,
                            fees,
                            paid,
                            gross.mean(),
                            len(prices.records),
                            prices.tally["部分"],
                            prices.tally["未成交"],
                            missing,
                            prices.tally["expired"],
                            max((r[4] for r in prices.closing), default=0),
                            nav.min(),
                            max(gross / nav[1:]),
                            int((gross > nav[1:]).sum()),
                            skipped,
                        ]
                    )
                    assets.extend([*key, s, amount] for s, amount in income.items())
                    hourly.append(net)
                    exposure.append(gross)
            if (phase + 1) % 6 == 0:
                print(job, name, phase, len(details), len(errors), flush=True)
    out = ROOT / f"{role}-{year}-{int(omit)}"
    out.mkdir(exist_ok=True, parents=True)
    header = "年 去除LAB 费用 启动 策略 复投 延迟秒 ".split()
    assert len(details) + len(errors) == (300 if role == "direct" else 240)
    for filename, keys, rows in [
        (
            "summary",
            "原配置 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 综合交易成本 资金费 平均持仓 成交笔数 部分 缺失 未成交额 到期 最长平仓秒 最低权益 最高敞口权益比 敞口超权益小时 暂缓",
            details,
        ),
        ("assets", "合约 净收益", assets),
        ("shortfalls", "原因 已成交笔数 部分 缺失", errors),
    ]:
        assert all(len(r) == len(header) + len(keys.split()) for r in rows)
        write_csv(out / (filename + ".csv"), header + keys.split(), rows)
    np.savez_compressed(out / "paths.npz", hourly=np.stack(hourly), gross=np.stack(exposure))
    files = {f: digest(out / f) for f in ("summary.csv", "assets.csv", "shortfalls.csv", "paths.npz")}
    frozen(
        out / "verified.json",
        dict(
            rows=len(details),
            failed=len(errors),
            trial=TEMPLATE,
            method=PLAN,
            files=files,
            source=digest(Path(__file__)),
        ),
    )
    return year, omit, role, len(details), len(errors)


def main(parallel):
    plan = OUT / "family-coverage.json"
    assert (
        digest(plan) == PLAN
        and digest(TRIAL / "trial.json") == TEMPLATE
        and all(digest(OUT / k) == v for k, v in read(plan)["sources"].items())
    )
    verify()
    jobs = [(y, o, r) for y, o in suites for r in ("direct", "slow")]
    with ProcessPoolExecutor(max_workers=parallel, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(run, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
