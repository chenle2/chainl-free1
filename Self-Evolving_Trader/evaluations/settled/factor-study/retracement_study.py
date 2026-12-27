from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter, defaultdict
import sys
import math
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from paired_engine import history, planned, config, Windowed, GROUPS
from family_review import ROOT, CASES, SOURCE
from matched_fills import Shortfall
from retracement_core import quotes, follow, POLICIES

HOME = ROOT / "gain-pullback"
INTENT = "17a59e26dcc03a9c3764fec353d476d89e155051bdab6c31b07fe723f90d223b"


def execute(job):
    year, o, cohort, tier, plans = job
    selected = list(GROUPS[:3])
    source = history(year, o, tier, selected)
    data = source.proposal
    frames = source.months
    markets = {a: quotes(source.quotes, a, b, v) for a, b, v, n, i, j in frames}
    results = []
    net = []
    missing = []
    assets = []
    triggers = []
    price_records = []
    lags = (0, 60, 180) if tier == "regular" else (180, 600)
    expected = 0
    for i, uid in enumerate(selected):
        model = config(uid, tier)
        options = plans[uid]
        for phase in range(cohort, 6, 2):
            instructions = planned(frames, phase, data["targets"][:, i], data["seen"][:, i])
            for lag in lags:
                original, count, cost, identity = source.reference[uid, phase, lag]
                for arm in options:
                    expected += 1
                    label = [year, o, tier, uid, phase, lag, arm, POLICIES[arm]]
                    engine = Windowed(lag, model["scenario"]["costs"], source.quotes)
                    engine.ends = {utc(a)[:7]: b for a, b, *_ in frames}
                    wealth = 10000.0
                    rates = turn = 0.0
                    contribution = defaultdict(float)
                    logs = []
                    seen = []
                    reactions = []
                    counts = Counter()
                    try:
                        for a, b, v, w, active in instructions:
                            rows, deals, values, signals, transactions, counters = follow(
                                v, model, a, b, w, active, engine, phase, wealth, markets[a], arm
                            )
                            assert len(rows) == (b - a) // 3600
                            logs.extend(rows)
                            wealth = rows[-1][2]
                            rates += math.fsum(q[4] for q in deals)
                            turn += math.fsum(abs(q[2] * q[3]) for q in deals)
                            for sym, money in values.items():
                                contribution[sym] += money
                            seen.extend(signals)
                            reactions.extend(transactions)
                            counts.update(counters)
                    except Shortfall as exc:
                        missing.append([*label, str(exc)])
                        continue
                    pnl = np.array([row[1] for row in logs])
                    nav = 10000 + np.r_[0.0, pnl.cumsum()]
                    assert len(pnl) == len(original) and nav.min() > 0 and np.isfinite(nav).all()
                    assert abs(pnl.sum() - math.fsum(contribution.values())) < 1.0e-6
                    assert engine.tally["estimated"] == 0 and abs(wealth - nav[-1]) < 1.0e-6
                    if not arm:
                        assert len(engine.records) == count and abs(cost - rates) < 1.0e-6
                        np.testing.assert_allclose(pnl, original, atol=1.0e-6, rtol=0)
                    dd = 100 * (1 - nav / np.maximum.accumulate(nav))
                    diff = pnl - original
                    funding = math.fsum(r[5] for r in logs)
                    gross = np.array([r[3] for r in logs])
                    assert len(seen) == len(reactions) == counts["新仓位"] + counts["原有仓位"]
                    assert len(seen) + counts["风控优先"] + counts["已退出"] == counts["信号触发"]
                    executed = sum(r[2] > 1.0e-8 for r in reactions)
                    results.append(
                        [
                            *label,
                            len(logs),
                            pnl.sum(),
                            pnl.mean(),
                            diff.mean(),
                            dd.max(),
                            pnl.min(),
                            pnl.reshape(-1, 24).sum(1).min(),
                            turn,
                            rates,
                            funding,
                            gross.mean(),
                            len(engine.records),
                            counts["有效观察"],
                            counts["收益达标"],
                            counts["信号触发"],
                            counts["风控优先"],
                            counts["已退出"],
                            counts["原有仓位"],
                            counts["新仓位"],
                            executed,
                            math.fsum(a[2] for a in reactions),
                            engine.tally["部分"],
                            engine.tally["未成交"],
                            (gross / nav[1:]).max(),
                        ]
                    )
                    net.append(pnl)
                    assets.extend([*label, s, v] for s, v in contribution.items())
                    for details, event in zip(seen, reactions, strict=True):
                        assert details[:2] == event[:2]
                        triggers.append([*label, *details, event[2], event[3]])
                    if arm == 0:
                        price_records.append([*label, count, cost, identity])
            print(year, o, cohort, tier, uid, phase, len(net), len(missing), flush=True)
    assert len(results) + len(missing) == expected
    output = HOME / f"{tier}-{year}-{o}-{cohort}"
    output.mkdir(exist_ok=True, parents=True)
    header = "年 剔除LAB 情景 策略 起点 延迟 方式 方案 "
    files = {}
    for file, fields, body in [
        (
            "levels",
            "小时 净收益 每小时 增量 最大回撤 最差小时 最差日 调仓额 综合交易成本 资金费 平均持仓 成交数 有效观察 达标 触发 风控优先 退出 原持仓 新持仓 实际减仓 减仓金额 部分 未成交 最高敞口权益比",
            results,
        ),
        ("assets", "合约 净收益", assets),
        (
            "signal",
            "动作时间 目标合约 续仓 数量 三十分钟收益率 四十五分钟收益率 回吐率 回吐条件 目标金额 实际全部金额 实际目标金额",
            triggers,
        ),
        ("missing", "原因", missing),
        ("reference", "已验成交数 交易成本 账本摘要", price_records),
    ]:
        f = output / (file + ".csv")
        names = (header + fields).split()
        assert all(len(item) == len(names) for item in body)
        write_csv(f, names, body)
        files[f.name] = digest(f)
    np.savez_compressed(output / "net.npz", pnl=np.stack(net))
    files["net.npz"] = digest(output / "net.npz")
    frozen(
        output / "verification.json",
        dict(
            plan=INTENT,
            program=digest(Path(__file__)),
            engine=digest(SOURCE / "retracement_core.py"),
            manifest=source.source,
            requested=plans,
            paths=len(net),
            failures=len(missing),
            files=files,
        ),
    )
    return year, o, cohort, len(net), len(missing)


def main(n, tier):
    assert tier in ("regular", "pressure")
    plan = ROOT / "gain-pullback.json"
    assert digest(plan) == INTENT and all(digest(ROOT / k) == v for k, v in read(plan)["sources"].items())
    participants = read(plan)["population"]
    assert participants == list(GROUPS[:3])
    if tier == "regular":
        plans = {name: list(range(7)) for name in participants}
    else:
        source = read(HOME / "regular-results.json")
        assert source["plan"] == INTENT and all(
            digest(HOME / name) == v for name, v in source["files"].items()
        )
        plans = {name: [0] + source["admitted"][name] for name in participants}
        for name, items in plans.items():
            if 1 in items and 3 not in items:
                items.append(3)
        assert any(len(v) > 1 for v in plans.values())
    tasks = [(y, o, k, tier, plans) for y, o in CASES for k in (0, 1)]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(execute, tasks)))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
