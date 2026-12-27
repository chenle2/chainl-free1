from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import math
import sys
import numpy as np
from paired_engine import history, planned, config, GROUPS, Windowed
from family_review import ROOT, SOURCE, CASES, validated
from budget_core import RULES, multiplier, replay, Shortfall
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv

FOLDER = ROOT / "growth-budget"
POLICY = "8616c04991f542498526bef7e9780ec8efb6e57bab0d538f6f44ffaccef925a0"


def assess(src, orders, model, proportion, lag, variant):
    actual = 10000.0
    peak = actual
    records = []
    decomposition = defaultdict(float)
    turnover = 0.0
    fees = 0.0
    fills = Windowed(lag, model["scenario"]["costs"], src.quotes)
    fills.ends = {utc(m)[:7]: e for m, e, v, n, i, j in src.months}
    for begin, end, view, signals, schedule in orders:
        ledger, trades, symbols, peak = replay(
            view, model, begin, end, signals, schedule, fills, 0, actual, peak, variant, proportion[begin]
        )
        assert len(ledger) == (end - begin) // 3600
        actual = ledger[-1][2]
        records.extend(ledger)
        turnover += math.fsum(abs(r[2] * r[3]) for r in trades)
        fees += math.fsum(r[4] for r in trades)
        for name, x in symbols.items():
            decomposition[name] += x
    net = np.array([r[1] for r in records])
    gross = np.array([r[3] for r in records])
    net_asset = 10000.0 + np.r_[0.0, net.cumsum()]
    assert np.isfinite(net_asset).all() and net_asset.min() > 0 and len(net) == len(src.proposal["clock"])
    assert math.isclose(net_asset.max(), peak, abs_tol=1.0e-6)
    assert abs(net.sum() - math.fsum(decomposition.values())) < 1.0e-6 and fills.tally["estimated"] == 0
    np.testing.assert_allclose(net_asset[1:], [r[2] for r in records], atol=1.0e-6, rtol=0)
    dd = 100 * (1 - net_asset / np.maximum.accumulate(net_asset))
    daily = net.reshape(-1, 24).sum(1)
    n = math.ceil(len(daily) * 0.05)
    funding = math.fsum(r[5] for r in records)
    elapsed = np.arange(len(dd))
    underwater = elapsed - np.maximum.accumulate(np.where(dd < 1.0e-10, elapsed, 0))
    actual_exposure = gross / net_asset[1:]
    return (
        [
            len(net),
            net.sum(),
            net.mean(),
            dd.max(),
            net.min(),
            daily.min(),
            np.sort(daily)[:n].mean(),
            int((dd > 1.0e-10).sum()),
            int(underwater.max()),
            turnover,
            fees,
            funding,
            len(fills.records),
            fills.tally["部分"],
            fills.tally["未成交"],
            gross.mean(),
            net.mean() * 10000 / gross.mean(),
            gross.max(),
            actual_exposure.max(),
            int((actual_exposure > 1).sum()),
            net_asset.min(),
        ],
        net,
        decomposition,
    )


def execute(job):
    y, omit, tier = job
    work = history(y, omit, tier, GROUPS[:2])
    data = work.proposal
    baseline, _, paths, failed, record = validated(y, omit, tier)
    assert not len(failed)
    full = {
        (int(r.启动), int(r.延迟秒)): (paths[i], int(r.成交笔数), float(r.综合交易成本))
        for i, r in baseline.iterrows()
        if r.策略 == GROUPS[0] and r.复投 == 1
    }
    proportion = {t: multiplier(v, n) for t, b, v, n, a, k in work.months}
    rows = []
    hourly = []
    coins = []
    errors = []
    for i, uid in enumerate(GROUPS[:2]):
        model = config(uid, tier)
        for phase in range(6):
            orders = planned(work.months, phase, data["targets"][:, i], data["seen"][:, i])
            for lag in (0, 60, 180) if tier == "regular" else (180, 600):
                for policy, meaning in enumerate(RULES):
                    prefix = [y, omit, tier, uid, phase, lag, policy, meaning]
                    try:
                        summary, net, effects = assess(work, orders, model, proportion, lag, policy)
                    except Shortfall as error:
                        errors.append([*prefix, str(error)])
                        continue
                    if not policy or (not i and policy == 4):
                        ref, fills, paid = (
                            work.reference[uid, phase, lag][:3] if not policy else full[phase, lag]
                        )
                        np.testing.assert_allclose(ref, net, atol=1.0e-6, rtol=0)
                        assert fills == summary[12] and abs(paid - summary[10]) < 1.0e-6
                    rows.append([*prefix, *summary])
                    hourly.append(net)
                    coins.extend([*prefix, s, g] for s, g in effects.items())
            print(job, uid, phase, len(rows), len(errors), flush=True)
    assert len(rows) + len(errors) == (360 if tier == "regular" else 240)
    dest = FOLDER / f"{tier}-{y}-{omit}"
    dest.mkdir(exist_ok=True, parents=True)
    keys = "年 剔除LAB 情景 账户 起点 延迟 策略 规则 ".split()
    for name, labels, values in [
        (
            "results",
            "小时 净收益 每小时 最大回撤 最差小时 最差日 尾部日均值 回撤中小时 最久未恢复 调仓额 交易成本 资金费 成交数 部分 未成交 平均持仓 每万元持仓每小时 最大持仓 最高敞口权益比 敞口超权益小时 最低权益",
            rows,
        ),
        ("coins", "合约 净收益", coins),
        ("errors", "原因", errors),
    ]:
        assert all(len(r) == len(keys) + len(labels.split()) for r in values)
        write_csv(dest / (name + ".csv"), keys + labels.split(), values)
    np.savez_compressed(dest / "values.npz", net=np.stack(hourly))
    files = {s: digest(dest / s) for s in ("results.csv", "coins.csv", "errors.csv", "values.npz")}
    frozen(
        dest / "verified.json",
        dict(
            plan=POLICY,
            source=digest(Path(__file__)),
            method=digest(SOURCE / "budget_core.py"),
            parent=work.source,
            checks=record,
            files=files,
            failed=len(errors),
            rows=len(rows),
        ),
    )
    return y, omit, tier, len(rows), len(errors)


def main(workers):
    protocol = ROOT / "growth-budget.json"
    assert digest(protocol) == POLICY and all(
        digest(ROOT / k) == v for k, v in read(protocol)["sources"].items()
    )
    assert read(protocol)["programs"] == list(GROUPS[:2])
    jobs = [(y, o, t) for y, o in CASES for t in ("regular", "pressure")]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(execute, jobs)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
