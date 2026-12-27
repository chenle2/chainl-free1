from pathlib import Path
import sys, math, csv
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sim.net_rate import factors, signals
from sim.portfolio_policy import bear_portfolio
from sim.validate_accounts import execution
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from reserved_factors import verify, GROUP, allocation, Windowed
from mixed_positions import data, guard_plan
from matched_fills import trace_matched, Shortfall
from minute_table import OUT

TRIAL = Path("evaluations/live/forward")
TEMPLATE = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"
METHOD = "f74344b984a666097e788bba5673d95dc21c980fa9ad97d147d3a54e75c783ad"
ROOT = OUT / "family-benchmark"
RATIO = {"base-relative": 0, "blend-half": 3, "blend-third": 5, "paired-third": 6, "regime-half": 7}
PLAIN = ("equal-long", "equal-short", "rate-short", "ridge-short", "cycle-momentum")
PROGRAMS = list(PLAIN) + list(RATIO)
suites = [(2023, False), (2024, False), (2025, False), (2026, False), (2026, True)]


def approved():
    assert digest(TRIAL / "trial.json") == TEMPLATE
    proof = read(TRIAL / "trial.json")
    made = {}
    for name in PROGRAMS + ["growth-short"]:
        f = TRIAL / name / "model.json"
        assert digest(f) == proof["versions"][name]
        model = read(f)
        assert model["capital"] == 10000 and model["lag_hours"] == 1 and model["threshold"] == 0.005
        assert model["spec"]["members"][0]["stride"] == 6
        assert model.get("reinvest", False) == (name in RATIO or name in ("cycle-momentum", "growth-short"))
        if name in RATIO:
            assert model.get("variant", {}).get("index", 0) == RATIO[name]
        made[name] = model
    for name, m in made.items():
        assert m["scenario"] == made["base-relative"]["scenario"]
        if "regressor" in m:
            assert m["regressor"] == made["base-relative"]["regressor"]
    assert proof["lead"] == 480
    assert (
        dict(made["ridge-short"], reinvest=True, lead_sec=made["growth-short"]["lead_sec"])
        == made["growth-short"]
    )
    return made


def costs(model, trial):
    rates = model["scenario"]["costs"]
    if trial == "regular":
        return rates
    assert trial == "pressure"
    return dict(rates, commission=rates["commission"] * 1.5, slippage=rates["slippage"] * 2)


def filters(model, models):
    standard = models["base-relative"]
    for k in (
        "market_cycle",
        "market_recovery",
        "short_guard",
        "neutral",
        "selloff",
        "relative_share",
        "scenario",
        "capital",
        "lag_hours",
        "threshold",
    ):
        assert model[k] == standard[k], k
    assert model["direction"]["config"] == standard["direction"]["config"]
    assert model["spec"]["members"] == standard["spec"]["members"]


def build(monthly, inputs, models, phase):
    result = {key: {} for key in PROGRAMS}
    for m in monthly:
        v = m.view
        p = v.panel
        assert p.time[m.initial] == m.start and m.initial == 960 and m.inputs is not None
        terms = factors(p)
        for name in PLAIN:
            params = models[name]
            fallback = signals(terms, params["spec"]["members"][0]) if "regressor" not in params else None
            prior = basket = None
            if "market_cycle" in params:
                market = params["market_cycle"]
                assert market["days"] == m.models[GROUP]["market_cycle"]["days"] == 200
                prior = m.previous[GROUP]
                basket = bear_portfolio(terms, market)
            weights, step = execution(v, m.initial, phase, 1, params, fallback, m.inputs, prior, basket, None)
            result[name][m.start] = (p.symbols, weights, step)
        legs = {i: allocation(m, inputs[m.start], phase, i, 1) for i in (0, 1, 5)}
        for name, idx in RATIO.items():
            result[name][m.start] = guard_plan(m, phase, legs, idx)[0]
        for name in PROGRAMS:
            symbols, weights, step = result[name][m.start]
            assert symbols == p.symbols and step == 6
            w = weights[m.initial + phase - 2 : len(p.time) - 2 : step]
            assert np.isfinite(w).all() and abs(w).max() <= 0.250001 and abs(w).sum(1).max() <= 1.000001
    return result


def references(year, omit, trial):
    p = OUT / "change-limit" / f"{trial}-{year}-{int(omit)}"
    rec = read(p / "verified.json")
    assert rec["failed"] == 0 and all(digest(p / k) == v for k, v in rec["files"].items())
    with (p / "table.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))[1:]
    path = np.load(p / "days.npz", allow_pickle=False)["hourly"]
    return {
        (int(r[3]), int(r[4]), int(r[5])): (path[i], int(r[16]), float(r[9]), float(r[13]))
        for i, r in enumerate(table)
    }


def run_case(job):
    year, omit, trial = job
    models = approved()
    roots, standard, monthly, start, stop, quote, signals = data(year, omit)
    filters(standard, models)
    anchors = references(year, omit, trial)
    samples = (0, 60, 180) if trial == "regular" else (180, 600)
    period = (stop - start) // 3600
    rows = []
    coins = []
    errors = []
    hours = []
    missed = []
    for phase in range(6):
        schedule = build(monthly, signals, models, phase)
        for name in PROGRAMS:

            def plan(view, initial):
                at = int(view.panel.time[initial - phase])
                symbols, weights, cadence = schedule[name][at]
                assert view.panel.symbols == symbols and cadence == 6
                return weights, cadence

            for flag in (False, True):
                label = "growth-short" if name == "ridge-short" and flag else name
                configured = bool(models[label].get("reinvest")) == flag
                if flag and not configured:
                    continue
                model = dict(standard, reinvest=flag)
                rate = costs(model, trial)
                model["scenario"] = dict(model["scenario"], costs=rate)
                for lag in samples:
                    key = [year, int(omit), trial, phase, label, int(flag), lag]
                    fills = Windowed(lag, rate, quote)
                    fills.ends = {utc(m.start)[:7]: m.end for m in monthly}
                    try:
                        ledger, trades, bycoin = trace_matched(roots, model, start, stop, plan, fills, phase)
                    except Shortfall as e:
                        errors.append(
                            [*key, str(e), len(fills.records), fills.tally["部分"], fills.tally["未成交"]]
                        )
                        continue
                    assert (
                        len(ledger) == period
                        and len(trades) == len(fills.records)
                        and fills.tally["estimated"] == 0
                    )
                    net = np.array([r[1] for r in ledger])
                    nav = 10000 + np.r_[0.0, net.cumsum()]
                    gross = np.array([r[3] for r in ledger])
                    assert (
                        nav.min() > 0
                        and np.isfinite(nav).all()
                        and abs(math.fsum(bycoin.values()) - net.sum()) < 1.0e-6
                    )
                    np.testing.assert_allclose([x[2] for x in ledger], nav[1:], atol=1e-6, rtol=0)
                    draw = 100.0 * max(1.0 - nav / np.maximum.accumulate(nav))
                    fees = math.fsum(r[4] for r in trades)
                    if not flag and label in RATIO:
                        path, total, peak, charges = anchors[phase, RATIO[label], lag]
                        assert (
                            total == len(trades)
                            and abs(draw - peak) < 1.0e-6
                            and abs(fees - charges) < 1.0e-6
                        )
                        np.testing.assert_allclose(net, path, atol=1.0e-6, rtol=0)
                    turnover = math.fsum(abs(r[2] * r[3]) for r in trades)
                    paid = math.fsum(r[5] for r in ledger)
                    not_done = math.fsum(abs(r[3] - r[4]) * r[6] for r in fills.messages)
                    rows.append(
                        [
                            *key,
                            int(configured),
                            period,
                            net.sum(),
                            net.mean(),
                            draw,
                            min(net),
                            net.reshape(-1, 24).sum(1).min(),
                            turnover,
                            fees,
                            paid,
                            gross.mean(),
                            len(trades),
                            fills.tally["部分"],
                            fills.tally["未成交"],
                            not_done,
                            fills.tally["expired"],
                            max((r[4] for r in fills.closing), default=0),
                            nav.min(),
                            max(gross / nav[1:]),
                            int((gross > nav[1:]).sum()),
                        ]
                    )
                    coins.extend([*key, s, v] for s, v in bycoin.items())
                    hours.append(net)
                    missed.extend([*key, *r] for r in fills.messages)
        print(job, phase, len(rows), len(errors), flush=True)
    target = ROOT / f"{trial}-{year}-{int(omit)}"
    target.mkdir(parents=True, exist_ok=True)
    columns = "年 去除LAB 费用 启动 策略 复投 延迟秒".split()
    assert len(rows) + len(errors) == 6 * len(samples) * 17
    for file, heading, table in [
        (
            "summary",
            "原配置 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 综合交易成本 资金费 平均持仓 成交笔数 部分 缺失 未成交额 到期 最长平仓秒 最低权益 最高敞口权益比 敞口超权益小时",
            rows,
        ),
        ("assets", "合约 净收益", coins),
        ("shortfalls", "原因 已成交笔数 部分 缺失", errors),
        ("missed", "时间 合约 原持仓 目标 实际 变动 价格 限制 受限次数", missed),
    ]:
        assert all(len(r) == len(columns) + len(heading.split()) for r in table)
        write_csv(target / (file + ".csv"), columns + heading.split(), table)
    np.savez_compressed(target / "paths.npz", hourly=np.stack(hours))
    files = {
        f: digest(target / f)
        for f in ("summary.csv", "assets.csv", "shortfalls.csv", "missed.csv", "paths.npz")
    }
    frozen(
        target / "verified.json",
        dict(
            rows=len(rows),
            failed=len(errors),
            trial=TEMPLATE,
            method=METHOD,
            files=files,
            source=digest(Path(__file__)),
        ),
    )
    return year, omit, trial, len(rows), len(errors), len(coins), len(missed)


def main(trial):
    assert trial in ("regular", "pressure")
    verify()
    method = OUT / "family-benchmark.json"
    assert digest(method) == METHOD and all(digest(OUT / k) == v for k, v in read(method)["sources"].items())
    jobs = [(y, o, trial) for y, o in suites]
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(run_case, jobs)))


if __name__ == "__main__":
    main(sys.argv[1])
