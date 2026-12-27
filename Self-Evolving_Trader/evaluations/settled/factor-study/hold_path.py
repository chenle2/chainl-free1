from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import sys
import math
import numpy as np
from family_review import ROOT, SOURCE, CASES, validated
from family_coverage import tape, participant, early_prices, restored
from family_benchmark import costs
from reserved_factors import Windowed
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.net_rate import signals
from hold_quantity import RULES, simulate
from weak_history import factors, scan
from matched_fills import Shortfall

HOME = ROOT / "hold-adjustment"
RULE = "a081625c584b22e54491fab15ea3c7ce29bde4c9c9d54d67f5b556c0b1badca6"


def windows(inputs, phase):
    frames = []
    for left, right, v, scores, matrix in inputs:
        calendar = np.arange(len(v.panel.time) - 960) % 48 == phase
        targets = {}
        for idx in np.flatnonzero(calendar):
            proposals = scan(Counter(), v, scores, matrix, 960 + idx)
            for tests, pair, _ in proposals:
                if 0 in tests:
                    assert idx + 2 not in targets
                    targets[idx + 2] = pair
        frames.append((left, right, v, scores, calendar, targets))
    return frames


def run(job):
    year, omit, half, tier, choices = job
    matches, _, paths, failed, source = validated(year, omit, "slow")
    assert failed.empty
    control = {
        (int(r.启动), int(r.延迟秒)): (paths[i], float(r.综合交易成本), int(r.成交笔数))
        for i, r in matches.iterrows()
        if r.费用 == tier
    }
    model = participant("rate")
    rates = costs(model, tier)
    model = dict(model, scenario=dict(model["scenario"], costs=rates))
    quote = early_prices if year == 2023 else restored
    months, start, stop = tape(year, omit, False)
    frames = [
        (a, b, v, signals(raw, model["spec"]["members"][0]), factors(year, v))
        for a, b, v, n, _, _, raw in months
    ]
    rows = []
    actions = []
    assets = []
    series = []
    missing = []
    lags = (0, 60, 180) if tier == "regular" else (180, 600)
    for phase in range(half, 48, 2):
        periods = windows(frames, phase)
        for lag in lags:
            benchmark, expenses, orders = control[phase, lag]
            for idx in choices:
                prefix = [year, omit, tier, phase, lag, idx, RULES[idx]]
                engine = Windowed(lag, rates, quote)
                engine.ends = {utc(a)[:7]: b for a, b, *_ in periods}
                capital = 10000.0
                cost = volume = 0.0
                legs = defaultdict(float)
                own = []
                records = []
                try:
                    for a, b, v, w, active, flags in periods:
                        ledger, trades, effects, events = simulate(
                            v, model, a, b, w, active, engine, phase, capital, flags, idx
                        )
                        assert len(ledger) == (b - a) // 3600
                        capital = ledger[-1][2]
                        records.extend(ledger)
                        own.extend(events)
                        cost += math.fsum(o[4] for o in trades)
                        volume += math.fsum(abs(o[2] * o[3]) for o in trades)
                        for s, g in effects.items():
                            legs[s] += g
                except Shortfall as e:
                    missing.append([*prefix, str(e)])
                    continue
                net = np.array([r[1] for r in records])
                assert len(net) == (stop - start) // 3600 and np.isfinite(net).all()
                nav = 10000.0 + np.r_[0.0, net.cumsum()]
                assert (
                    abs(nav[-1] - capital) < 1.0e-6
                    and nav.min() > 0
                    and abs(math.fsum(legs.values()) - net.sum()) < 1.0e-6
                )
                assert engine.tally["estimated"] == 0
                if idx == 0:
                    assert len(engine.records) == orders and abs(cost - expenses) < 1.0e-6 and not own
                    np.testing.assert_allclose(benchmark, net, atol=1.0e-6, rtol=0)
                change = net - benchmark
                draw = 100 * max(1 - nav / np.maximum.accumulate(nav))
                funding = math.fsum(r[5] for r in records)
                gross = math.fsum(r[3] for r in records) / len(records)
                counts = Counter(e[2] for e in own if abs(e[-1]) > 1.0e-7)
                rows.append(
                    [
                        *prefix,
                        len(net),
                        net.sum(),
                        net.mean(),
                        change.mean(),
                        draw,
                        net.min(),
                        net.reshape(-1, 24).sum(1).min(),
                        volume,
                        cost,
                        funding,
                        gross,
                        len(engine.records),
                        counts["减仓"],
                        counts["恢复"],
                        len(own),
                        engine.tally["部分"],
                        engine.tally["未成交"],
                    ]
                )
                series.append(net)
                actions.extend([*prefix, *r] for r in own)
                assets.extend([*prefix, s, w] for s, w in legs.items())
        if phase % 8 in (6, 7):
            print(job[:4], phase, len(rows), len(missing), flush=True)
    where = HOME / f"{tier}-{year}-{omit}-{half}"
    where.mkdir(exist_ok=True, parents=True)
    names = "年 剔除LAB 情景 起点 延迟 版本 规则 "
    outputs = {}
    assert len(rows) + len(missing) == 24 * len(lags) * len(choices)
    for label, headers, items in [
        (
            "results",
            "小时 净收益 每小时 增量 最大回撤 最差小时 最差日 调仓额 交易成本 资金费 平均持仓 成交数 减仓次数 恢复次数 检查次数 部分 未成交",
            rows,
        ),
        ("changes", "时间 合约 动作 已有多头 先前数量 实际数量 参考价 仓位改动", actions),
        ("coins", "合约 净收益", assets),
        ("unavailable", "状态", missing),
    ]:
        f = where / (label + ".csv")
        fields = (names + headers).split()
        assert all(len(r) == len(fields) for r in items)
        write_csv(f, fields, items)
        outputs[f.name] = digest(f)
    np.savez_compressed(where / "pnl.npz", net=np.stack(series))
    outputs["pnl.npz"] = digest(where / "pnl.npz")
    frozen(
        where / "checked.json",
        dict(
            plan=RULE,
            baseline=source,
            program=digest(Path(__file__)),
            engine=digest(SOURCE / "hold_quantity.py"),
            rows=len(rows),
            missing=len(missing),
            files=outputs,
        ),
    )
    return year, omit, half, tier, len(rows), len(missing)


def main(n, tier, codes):
    plan = ROOT / "hold-adjustment.json"
    assert digest(plan) == RULE and all(digest(ROOT / k) == v for k, v in read(plan)["sources"].items())
    assert tier in ("regular", "pressure")
    choices = tuple(int(v) for v in codes.split(","))
    assert choices[0] == 0 and len(set(choices)) == len(choices) and set(choices) <= set(range(7))
    tasks = [(y, o, h, tier, choices) for y, o in CASES for h in (0, 1)]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(run, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3])
