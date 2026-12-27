from __future__ import annotations
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import math
import sys
import numpy as np
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from paired_engine import history, planned, config, Windowed
from family_review import ROOT, SOURCE, CASES
from matched_fills import Shortfall
from loss_engine import decompose
from turn_engine import run_path, rules
from flow_reversal import FILE, TERMS

PROOF = "abd2117655c9cd938e68de3ccb0d52df8d1b8861294123b5c2380a3882e17492"
OUT = ROOT / "turn-activity"
ORDER = ("regime-half", "relative-ratio-buffer", "ridge-short")
VARIANTS = (*TERMS["grid"], "仅依据价格", "区间内首次触发")
LABEL = "年 剔除LAB 情景 策略 起点 延迟 版本 方案 "
FIELDS = "小时 净收益 每小时 最大回撤 最差日 最差小时 平均持仓 单位持仓收益 平均净持仓 平均绝对净持仓 最大合约比例均值 调仓额 交易成本 资金费 成交数 部分 未成交 方向 选币 仓位 成本影响 资金费影响 平仓准备影响 动作次数 有调整次数 目标减仓额 实际减仓额"


def ruleset():
    plan = ROOT / "turn-activity.json"
    assert digest(plan) == PROOF
    case = read(plan)
    assert all(digest(Path(k)) == v for k, v in case["sources"].items())
    assert case["design"]["id"] == digest(FILE)
    assert read(FILE)["rules"] == TERMS
    assert TERMS["n"] == 12 and TERMS["limit"] == 8 and len(VARIANTS) == 6


def settle(source, model, calendar, lag, phase, turn, code):
    market = Windowed(lag, model["scenario"]["costs"], source.quotes)
    market.ends = {utc(a)[:7]: b for a, b, *_ in source.months}
    amount = 10000.0
    costs = 0.0
    turnover = 0.0
    positions = []
    changes = []
    totals = defaultdict(float)
    for left, right, v, signals, times in calendar:
        account, trades, coins, units, credits, events = run_path(
            v, model, left, right, signals, times, market, phase, amount, turn[left], code
        )
        parts = decompose(v, units, account, signals, times)
        np.testing.assert_allclose(credits.sum(1), parts[:, 6], atol=1.0e-6, rtol=0)
        positions.append(parts)
        changes.extend(events)
        amount = account[-1][2]
        costs += math.fsum(fill[4] for fill in trades)
        turnover += math.fsum(abs(fill[2] * fill[3]) for fill in trades)
        for name, value in coins.items():
            totals[name] += value
    v = np.concatenate(positions)
    nav = 10000.0 + np.r_[0.0, v[:, 6].cumsum()]
    assert np.isfinite(v).all() and nav.min() > 0 and abs(v[:, 6].sum() - math.fsum(totals.values())) < 1.0e-6
    assert abs(amount - nav[-1]) < 1.0e-6 and not market.tally["estimated"]
    draw = 100 * (1 - nav / np.maximum.accumulate(nav))
    size = v[:, 9].mean()
    net = v[:, 6]
    daily = net.reshape(-1, 24).sum(1)
    stats = [
        len(v),
        net.sum(),
        net.mean(),
        draw.max(),
        daily.min(),
        net.min(),
        size,
        net.mean() * 10000 / size,
        v[:, 8].mean(),
        abs(v[:, 8]).mean(),
        v[:, 10].mean(),
        turnover,
        costs,
        -v[:, 4].sum(),
        len(market.records),
        market.tally["部分"],
        market.tally["未成交"],
        *v[:, :6].mean(0),
    ]
    return stats, totals, net, changes


def process(job):
    year, omit, tier, dry = job
    source = history(year, omit, tier, ORDER)
    times = source.proposal["clock"]
    assert np.diff(times).min() == np.diff(times).max() == 3600
    shifts = (0, 60, 180) if tier == "regular" else (180, 600)
    evidence = {k: rules(v, n, 1) for k, _, v, n, *_ in source.months}
    results = []
    ledger = []
    checks = []
    gaps = []
    assets = []
    events = []
    for index in (2, 0, 1):
        uid = ORDER[index]
        model = config(uid, tier)
        assert model["lag_hours"] == 1 and not model["reinvest"]
        for phase in range(6):
            schedule = planned(
                source.months, phase, source.proposal["targets"][:, index], source.proposal["seen"][:, index]
            )
            for lag in shifts:
                reference, n, fees, version = source.reference[uid, phase, lag]
                for code, title in enumerate(VARIANTS):
                    head = [year, omit, tier, uid, phase, lag, code, title]
                    try:
                        metrics, coins, net, actions = settle(
                            source, model, schedule, lag, phase, evidence, code
                        )
                    except Shortfall as err:
                        gaps.append([*head, str(err)])
                        if not code:
                            raise
                        continue
                    if code == 0:
                        np.testing.assert_allclose(net, reference, atol=1.0e-6, rtol=0)
                        assert abs(metrics[12] - fees) < 1.0e-6 and metrics[14] == n
                        checks.append(
                            [*head, float(abs(net - reference).max()), metrics[12] - fees, n, version]
                        )
                    events.extend([*head, utc(r[0]), *r[1:]] for r in actions)
                    metrics.extend(
                        [
                            len(actions),
                            sum(q[4] > 0 for q in actions),
                            math.fsum(q[3] for q in actions),
                            math.fsum(q[4] for q in actions),
                        ]
                    )
                    results.append([*head, *metrics])
                    ledger.append(net)
                    assets.extend([*head, s, c] for s, c in coins.items())
                    if dry:
                        print(uid, phase, lag, code, len(actions), len(net), flush=True)
                if dry:
                    return "完成一个起点的校验", len(results), len(gaps)
        print(year, omit, tier, uid, len(results), len(events), len(gaps), flush=True)
    dest = OUT / f"{tier}-{year}-{int(omit)}"
    dest.mkdir(exist_ok=True, parents=True)
    proofs = {}
    for key, names, rows in [
        ("accounts", FIELDS, results),
        ("events", "时间 时钟 合约 目标额 实际额 原净仓位 新净仓位 收涨数 主动买多合约数", events),
        ("failed", "原因", gaps),
        ("assets", "合约 净收益", assets),
        ("base", "最大收益差 成本差 成交数 来源", checks),
    ]:
        path = dest / (key + ".csv")
        header = (LABEL + names).split()
        assert all(len(r) == len(header) for r in rows), (key, len(header), len(rows[0]))
        write_csv(path, header, rows)
        proofs[path.name] = digest(path)
    assert len(results) + len(gaps) == 6 * 6 * len(ORDER) * len(shifts) and 6 * len(checks) == len(
        results
    ) + len(gaps)
    f = dest / "net.npz"
    paths = np.stack(ledger)
    if f.exists():
        with np.load(f, allow_pickle=False) as q:
            np.testing.assert_allclose(paths, q["pnl"], rtol=0, atol=1.0e-10)
    else:
        np.savez_compressed(f, pnl=paths)
    proofs[f.name] = digest(f)
    frozen(
        dest / "verified.json",
        dict(
            plan=PROOF,
            source=source.source,
            code=digest(Path(__file__)),
            engine=digest(SOURCE / "turn_engine.py"),
            files=proofs,
            rows=len(results),
            lost=len(gaps),
        ),
    )
    return job, len(results), len(gaps)


def run(workers, scope):
    ruleset()
    assert scope in ("test", "main") and 1 <= workers <= 10
    if scope == "test":
        print(process((2024, 0, "regular", True)))
        return
    jobs = [(y, o, t, False) for y, o in CASES for t in ("regular", "pressure")]
    assert len(jobs) == 10
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(process, jobs))
    print(result, flush=True)
    print("路径", sum(x[1] for x in result), "未完成", sum(x[2] for x in result))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
