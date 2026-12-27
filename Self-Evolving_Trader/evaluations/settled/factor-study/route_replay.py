import sys
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges, sample
from sim.regime_observation import digest
from route_training import STORE, VERSIONS, weights, series, CASES
from route_features import HOME, RULE, check
from family_review import validated, SOURCE
from family_benchmark import costs, approved
from family_coverage import selected, restored, POOL
from matched_fills import Shortfall
from reserved_factors import Windowed
from weekly_ordered import trace_schedule


def validation(key):
    year, omit = key
    stem = f"{year}-{omit}"
    data = series(*key)
    info = read(STORE / (stem + ".json"))
    f = STORE / (stem + ".npz")
    assert (
        info["code"] == digest(SOURCE / "route_training.py")
        and info["rule"] == RULE
        and info["values"] == digest(f)
    )
    assert info["sources"][stem] == data["proof"]
    with np.load(f, allow_pickle=False) as obj:
        choices = obj["actions"]
    assert choices.shape == (len(data["clock"]), len(VERSIONS))
    permit = data["seen"][np.arange(len(choices))[:, None], choices]
    assert permit.all()
    return data, choices, digest(STORE / (stem + ".json"))


def panels(key, data):
    year, omit = key
    source = selected()
    if omit:
        source[year] = POOL
    dates = data["clock"]
    start = int(dates[0])
    end = int(dates[-1] + 3600)
    months = []
    for a, b in month_edges(start, end):
        v, first = sample(source[year], "20", a, b)
        k = (a - start) // 3600
        h = (b - start) // 3600
        assert first == 960 and np.array_equal(v.panel.time[first:], dates[k:h])
        assert (np.array(v.panel.symbols) == data["symbols"][k:h]).all()
        months.append((a, b, v, first, k, h))
    return months


def assignment(months, signals, phase):
    scheduled = []
    for a, b, v, first, lo, hi in months:
        w = signals[lo:hi]
        targets = np.zeros_like(v.panel.close)
        targets[first - 2 : first - 2 + len(w)] = w
        trigger = np.arange(len(w)) % 6 == phase
        scheduled.append((a, b, v, targets, trigger))
    return scheduled


def simulate(job):
    year, omit, tier = job
    key = year, omit
    original = approved()["regime-half"]
    fees = costs(original, tier)
    config = dict(original, reinvest=False, scenario=dict(original["scenario"], costs=fees))
    data, choices, identity = validation(key)
    frames = panels(key, data)
    a, _, paths, missing, comparison = validated(year, omit, tier)
    assert missing.empty
    wagers = a[(a.策略 == "regime-half") & (a.复投 == 0)]
    anchors = {(int(r.启动), int(r.延迟秒)): (paths[i], int(r.成交笔数)) for i, r in wagers.iterrows()}
    rows = []
    outcomes = []
    assets = []
    errors = []
    for version, name in enumerate(VERSIONS):
        candidate = weights(data["targets"], choices, version)
        turnover = abs(candidate - data["targets"][:, 0]).sum(1)
        for phase in range(6):
            events = assignment(frames, candidate, phase)
            for lag in (0, 60, 180) if tier == "regular" else (180, 600):
                prefix = [year, omit, tier, phase, lag, version, name]
                engine = Windowed(lag, fees, restored)
                engine.ends = {utc(t)[:7]: b for t, b, v, n, k, h in frames}
                balance = 10000.0
                positions = {}
                ledger = []
                trades = []
                try:
                    for left, right, view, target, active in events:
                        hourly, orders, by_asset = trace_schedule(
                            view, config, left, right, target, active, engine, phase, balance
                        )
                        balance = hourly[-1][2]
                        ledger.extend(hourly)
                        trades.extend(orders)
                        for sym, x in by_asset.items():
                            positions[sym] = positions.get(sym, 0.0) + x
                except Shortfall as error:
                    errors.append([*prefix, str(error)])
                    continue
                assert engine.tally["estimated"] == 0 and len(engine.records) == len(trades)
                net = np.array([r[1] for r in ledger])
                assert (
                    len(net) == len(data["clock"]) and abs(math.fsum(positions.values()) - net.sum()) < 1.0e-6
                )
                nav = 10000.0 + np.r_[0.0, net.cumsum()]
                assert nav.min() > 0
                np.testing.assert_allclose(nav[1:], np.array([x[2] for x in ledger]), atol=1.0e-6, rtol=0)
                gross = np.array([row[3] for row in ledger])
                ref, num = anchors[phase, lag]
                if version == 0:
                    assert num == len(trades)
                    np.testing.assert_allclose(net, ref, atol=1.0e-6, rtol=0)
                delta = net - ref
                rows.append(
                    [
                        *prefix,
                        len(net),
                        net.sum(),
                        net.mean(),
                        100 * max(1 - nav / np.maximum.accumulate(nav)),
                        net.min(),
                        net.reshape(-1, 24).sum(1).min(),
                        math.fsum(abs(r[2] * r[3]) for r in trades),
                        math.fsum(r[4] for r in trades),
                        math.fsum(r[5] for r in ledger),
                        gross.mean(),
                        len(trades),
                        engine.tally["部分"],
                        engine.tally["未成交"],
                        max(gross / nav[1:]),
                        (turnover[phase::6] > 1.0e-8).sum(),
                        delta.mean(),
                        delta[ref < 0].sum(),
                        delta[ref >= 0].sum(),
                    ]
                )
                outcomes.append(net)
                assets.extend([*prefix, s, v] for s, v in positions.items())
        print(job, name, len(rows), len(errors), flush=True)
    dest = HOME / f"{tier}-{year}-{omit}"
    dest.mkdir(exist_ok=True)
    keys = "年 剔除LAB 情景 启动 延迟 版本 方式 ".split()
    for f, labels, table in [
        (
            "paths",
            "小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 交易成本 资金费 平均持仓 成交数 部分 缺失 最高敞口权益比 改动批次 每小时增量 原亏损时段变化 原盈利或持平时段变化",
            rows,
        ),
        ("assets", "合约 净收益", assets),
        ("errors", "原因", errors),
    ]:
        assert all(len(row) == len(keys) + len(labels.split()) for row in table)
        write_csv(dest / (f + ".csv"), keys + labels.split(), table)
    assert len(rows) + len(errors) == len(VERSIONS) * 6 * (3 if tier == "regular" else 2)
    np.savez_compressed(dest / "hourly.npz", net=np.stack(outcomes))
    files = {f: digest(dest / f) for f in ("paths.csv", "assets.csv", "errors.csv", "hourly.npz")}
    frozen(
        dest / "verified.json",
        dict(
            rule=RULE,
            forecast=identity,
            baseline=comparison,
            code=digest(Path(__file__)),
            files=files,
            rows=len(rows),
            failed=len(errors),
        ),
    )
    return year, omit, tier, len(rows), len(errors)


def main(workers):
    check()
    jobs = [(y, o, c) for y, o in CASES[1:] for c in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(simulate, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
