from __future__ import annotations
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from collections import defaultdict
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.rate_audit import write_csv
from family_review import ROOT, CASES, SOURCE
from paired_engine import history, planned, config, Windowed
from loss_engine import tracked, decompose
from matched_fills import Shortfall

PLAN = "e883dc58145df24da87b463debb81c47f038a715d5a2a3a2f536030f5bd5d379"
HOME = ROOT / "side-allocation"
BASE = ("regime-half", "relative-ratio-buffer", "ridge-short")
TITLES = (
    "岭回归空头",
    "岭回归空头减半",
    "岭回归空头与等权多头",
    "岭回归空头与持仓差异多头",
    "持仓差异多头与等权空头",
    "持仓差异优先留仓",
    "反弹减半",
    "持仓差异对冲一半",
    "持仓差异对冲全部",
    "等权对冲一半",
    "等权对冲全部",
    "净方向一侧缩减一半",
    "净方向一侧缩减全部",
)


def adjust(index, original, direct, active):
    net = original.sum(1, keepdims=True)
    threshold = abs(net) > 0.05
    proportion = 0.5 if index % 2 else 1.0
    base = abs(original).sum(1, keepdims=True)
    ok = (~threshold[:, 0]) | active if index in (7, 8) else np.ones(len(net), bool)
    if index in (7, 8):
        secondary = np.where(direct * net < 0.0, abs(direct) * 2.0, 0.0)
    elif index in (9, 10):
        secondary = np.full_like(original, 1.0 / original.shape[1])
    else:
        same = np.where(original * net > 0.0, abs(original), 0.0)
        secondary = same / np.maximum(1.0e-10, same.sum(1, keepdims=True))
    positions = original - proportion * np.where(threshold, net, 0.0) * secondary
    result = positions * np.minimum(1.0, base / np.maximum(1.0e-10, abs(positions).sum(1, keepdims=True)))
    values = np.clip(result, -0.25, 0.25)
    assert np.all(abs(values).sum(1) <= base[:, 0] + 1.0e-7)
    return values, ok


def rules(data):
    raw = data["targets"]
    standard = raw[:, 0]
    direct = raw[:, 1]
    hedge = raw[:, 2]
    gap = data["seen"][:, 1]
    all_times = np.ones(len(raw), bool)
    positive = np.maximum(direct, 0.0)
    assert np.all(hedge <= 0.0) and np.isfinite(raw).all()
    np.testing.assert_allclose(positive[gap].sum(1), 0.5, rtol=0, atol=1.0e-9)
    mass = -hedge.sum(1, keepdims=True)
    equal = 0.5 / hedge.shape[1]
    yield hedge, all_times
    yield hedge * 0.5, all_times
    yield hedge * 0.5 + mass * equal, all_times
    yield hedge * 0.5 + mass * positive, gap | (mass[:, 0] < 1.0e-10)
    yield positive - equal, gap
    yield direct, gap
    yield standard, all_times
    for idx in range(7, len(TITLES)):
        yield adjust(idx, standard, direct, gap)


def settle(source, model, calendar, lag):
    market = Windowed(lag, model["scenario"]["costs"], source.quotes)
    market.ends = {utc(a)[:7]: b for a, b, *_ in source.months}
    amount = 10000.0
    costs = 0.0
    turnover = 0.0
    positions = []
    totals = defaultdict(float)
    for left, right, v, signals, times in calendar:
        account, trades, coins, units, credits = tracked(
            v, model, left, right, signals, times, market, 0, amount
        )
        parts = decompose(v, units, account, signals, times)
        np.testing.assert_allclose(credits.sum(1), parts[:, 6], atol=1.0e-6, rtol=0)
        positions.append(parts)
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
    changes = net.reshape(-1, 24).sum(1)
    stats = [
        len(v),
        net.sum(),
        net.mean(),
        draw.max(),
        changes.min(),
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
    return stats, totals, net


def process(job):
    year, omit, tier = job
    source = history(year, omit, tier, BASE)
    model = config(BASE[1], tier)
    for uid in BASE:
        m = config(uid, tier)
        assert all(m[k] == model[k] for k in ("scenario", "threshold", "lag_hours", "capital", "reinvest"))
    rows = []
    assets = []
    outcomes = []
    errors = []
    lagged = (0, 60, 180) if tier == "regular" else (180, 600)
    for idx, (targets, mask) in enumerate(rules(source.proposal)):
        assert np.all(abs(targets).sum(1) <= 1.000001) and abs(targets).max() <= 0.250001
        for phase in range(6):
            batches = planned(source.months, phase, targets, mask)
            for delay in lagged:
                tag = [year, omit, tier, phase, delay, idx, TITLES[idx]]
                try:
                    result, names, hourly = settle(source, model, batches, delay)
                except Shortfall as missing:
                    errors.append([*tag, str(missing)])
                    continue
                if idx in (0, 5, 6):
                    leader = {0: BASE[2], 5: BASE[1], 6: BASE[0]}[idx]
                    path, count, paid, _ = source.reference[leader, phase, delay]
                    np.testing.assert_allclose(hourly, path, atol=1.0e-6, rtol=0)
                    assert result[14] == count and abs(result[12] - paid) < 1.0e-6
                rows.append([*tag, *result])
                assets.extend([*tag, asset, v] for asset, v in names.items())
                outcomes.append(hourly)
        print(job, idx, len(rows), len(errors), flush=True)
    assert len(rows) + len(errors) == 6 * len(lagged) * len(TITLES)
    dest = HOME / f"{tier}-{year}-{omit}"
    dest.mkdir(exist_ok=True, parents=True)
    key = "年 剔除LAB 情景 起点 延迟 版本 方案 "
    outputs = {}
    for suffix, label, values in [
        (
            "accounts",
            "小时 净收益 每小时 最大回撤 最差日 最差小时 平均持仓 单位持仓收益 平均净持仓 平均绝对净持仓 最大合约比例均值 调仓额 交易成本 资金费 成交数 部分 未成交 方向 选币 仓位 成本影响 资金费影响 平仓准备影响",
            rows,
        ),
        ("assets", "合约 净收益", assets),
        ("failed", "原因", errors),
    ]:
        f = dest / (suffix + ".csv")
        columns = (key + label).split()
        assert all(len(r) == len(columns) for r in values)
        write_csv(f, columns, values)
        outputs[f.name] = digest(f)
    np.savez_compressed(dest / "net.npz", pnl=np.stack(outcomes))
    outputs["net.npz"] = digest(dest / "net.npz")
    frozen(
        dest / "completed.json",
        dict(
            plan=PLAN,
            code=digest(Path(__file__)),
            prices=digest(SOURCE / "loss_engine.py"),
            inputs=source.source,
            files=outputs,
            rows=len(rows),
            gaps=len(errors),
        ),
    )
    return year, omit, tier, len(rows), len(errors)


def main(count):
    evidence = ROOT / "side-allocation.json"
    assert digest(evidence) == PLAN and all(
        digest(ROOT / k) == v for k, v in read(evidence)["sources"].items()
    )
    jobs = [(y, o, tier) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=count, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(process, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
