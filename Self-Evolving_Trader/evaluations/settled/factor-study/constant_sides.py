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
from loss_engine import decompose
from side_targets import directed, MODES
from matched_fills import Shortfall

PLAN = "8061956da35dd2195a68115ffab7825511b6a499f954edceddf4ea081d44b72c"
HOME = ROOT / "preserve-sides"
BASE = ("regime-half", "relative-ratio-buffer", "ridge-short")


def settle(source, model, calendar, lag, variant):
    market = Windowed(lag, model["scenario"]["costs"], source.quotes)
    market.ends = {utc(a)[:7]: b for a, b, *_ in source.months}
    amount = 10000.0
    costs = 0.0
    turnover = 0.0
    positions = []
    checks = []
    start = source.proposal["clock"][0]
    totals = defaultdict(float)
    for left, right, v, signals, times in calendar:
        i, j = int((left - start) // 3600), int((right - start) // 3600)
        direct = source.proposal["targets"][i:j, 1]
        active = source.proposal["seen"][i:j, 1]
        account, trades, coins, units, credits, events = directed(
            v, model, left, right, signals, times, market, 0, amount, direct, active, variant
        )
        if variant:
            assert len(events) == int((active & times).sum())
            array = np.array(events)
            assert len(array) > 0
            checks.append(
                [
                    utc(left),
                    len(events),
                    np.sum(array[:, 3] + array[:, 7] > 1.0e-6),
                    np.max(abs(array[:, 1])),
                    np.max(abs(array[:, 5])),
                    math.fsum(array[:, 3]),
                    math.fsum(array[:, 7]),
                ]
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
    return stats, totals, net, checks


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
    evidence = []
    targets = source.proposal["targets"][:, 0]
    mask = source.proposal["seen"][:, 0]
    for idx in range(len(MODES)):
        assert np.all(abs(targets).sum(1) <= 1.000001) and abs(targets).max() <= 0.250001
        for phase in range(6):
            batches = planned(source.months, phase, targets, mask)
            for delay in lagged:
                tag = [year, omit, tier, phase, delay, idx, MODES[idx]]
                try:
                    result, names, hourly, checks = settle(source, model, batches, delay, idx)
                except Shortfall as missing:
                    errors.append([*tag, str(missing)])
                    continue
                if idx == 0:
                    leader = BASE[0]
                    path, count, paid, _ = source.reference[leader, phase, delay]
                    np.testing.assert_allclose(hourly, path, atol=1.0e-6, rtol=0)
                    assert result[14] == count and abs(result[12] - paid) < 1.0e-6
                evidence.extend([*tag, *r] for r in checks)
                rows.append([*tag, *result])
                assets.extend([*tag, asset, v] for asset, v in names.items())
                outcomes.append(hourly)
        print(job, idx, len(rows), len(errors), flush=True)
    assert len(rows) + len(errors) == 6 * len(lagged) * len(MODES)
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
        (
            "balances",
            "月 可用时段 目标调整时段 多头金额最大偏差 空头金额最大偏差 多头调整额 空头调整额",
            evidence,
        ),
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
            target=digest(SOURCE / "side_targets.py"),
            inputs=source.source,
            files=outputs,
            rows=len(rows),
            gaps=len(errors),
        ),
    )
    return year, omit, tier, len(rows), len(errors)


def main(count):
    evidence = ROOT / "preserve-sides.json"
    assert digest(evidence) == PLAN and all(
        digest(ROOT / k) == v for k, v in read(evidence)["sources"].items()
    )
    jobs = [(y, o, tier) for y, o in CASES for tier in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=count, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(process, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
