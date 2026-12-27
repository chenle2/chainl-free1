from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import math
import gc
import numpy as np
from family_review import ROOT, SOURCE, CASES
from paired_engine import history, planned, config, Windowed, GROUPS
from minute_table import month_table
from loss_engine import decompose
from allocation_scale import simulate, Shortfall
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc

PLAN = "535194621406937e3a8fbd941093b4e810e8e47a495a2543b2ae1bcb9b0fa70d"
STUDY = ROOT / "capacity-check"
STRATEGIES = ("relative-ratio-buffer", "regime-half")
SCALES = (10000, 5000, 2500, 1000, 500)
BUDGETS = [(10000, v) for v in SCALES] + [(v, v) for v in SCALES if v != 10000]
BASE = "情景 起点 延迟 策略 本金 上限 年 剔除LAB 跨年"
STATS = "期初净值 期末净值 小时 每小时 净收益 最差小时 最差日 最大回撤 最大回撤额 平均持仓 平均净持仓 交易总额 交易成本 资金费支出 成交数 部分 未成交 交易时点 被动调整 预算收缩 计划金额 限额后金额 预期持仓笔 最小量或金额受限 受限目标金额 取整金额偏差 增量不足次数 增量受限金额 最终绝对偏离 最终净额偏离 实际目标金额 实际完成金额 最高持仓权益比 高于权益小时"


def scored(source, schedule, model, delay, amount, limit):
    rules = model["scenario"]["costs"]
    venue = Windowed(delay, rules, source.quotes)
    venue.ends = {utc(t)[:7]: e for t, e, *_ in source.months}
    bankroll = amount
    held = []
    receipts = []
    fees = turnover = 0.0
    stats = np.zeros(17)
    worst_ratio = 0.0
    for a, b, v, orders, ticks in schedule:
        ledger, trades, coins, positions, contribution, observation = simulate(
            v, dict(model, capital=limit), a, b, orders, ticks, venue, 0, bankroll
        )
        parts = decompose(v, positions, ledger, orders, ticks)
        np.testing.assert_allclose(contribution.sum(1), parts[:, 6], rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(
            np.cumsum(parts[:, 6]) + bankroll,
            np.array(ledger, dtype=object)[:, 2].astype(float),
            rtol=0.0,
            atol=1.0e-6,
        )
        assert abs(math.fsum(coins.values()) - parts[:, 6].sum()) < 1.0e-6
        bankroll = ledger[-1][2]
        delta = math.fsum(r[4] for r in trades)
        fees += delta
        turnover += math.fsum(abs(r[2] * r[3]) for r in trades)
        worst_ratio = max(worst_ratio, float(observation[15]))
        stats += observation
        held.append(parts)
        receipts.append(
            [
                utc(a)[:7],
                len(ledger),
                float(parts[:, 6].sum()),
                float(parts[:, 9].mean()),
                len(trades),
                delta,
                observation[5],
                observation[6],
                observation[9],
                observation[11],
                observation[13],
            ]
        )
    stats[15] = worst_ratio
    value = np.concatenate(held)
    net = value[:, 6]
    nav = np.r_[amount, amount + net.cumsum()]
    assert abs(nav[-1] - bankroll) < 1.0e-6 and nav.min() > 0 and not venue.tally["estimated"]
    high = np.maximum.accumulate(nav)
    if abs(fees + value[:, 3].sum() + value[:, 5].sum()) > 1.0e-5:
        raise ValueError("回放成本和期末平仓准备不一致")
    record = [
        amount,
        bankroll,
        len(net),
        net.mean(),
        net.sum(),
        net.min(),
        net.reshape(-1, 24).sum(1).min(),
        100.0 * (1.0 - nav / high).max(),
        (high - nav).max(),
        value[:, 9].mean(),
        value[:, 8].mean(),
        turnover,
        fees,
        -value[:, 4].sum(),
        len(venue.records),
        venue.tally["部分"],
        venue.tally["未成交"],
        *stats,
    ]
    return net, record, receipts


def process(job):
    tier, slot, pilot = job
    delay = 60 * slot if tier == "regular" and slot < 2 else 180 if tier == "regular" or slot == 0 else 600
    subset = range(6)
    capital = {}
    results = []
    paths = []
    coverage = []
    disabled = []
    errors = []
    controls = []
    for year, omit in CASES:
        current = history(year, omit, tier, STRATEGIES)
        for uid in STRATEGIES:
            index = GROUPS.index(uid)
            params = config(uid, tier)
            assert not params["reinvest"] and params["capital"] == 10000
            instructions = current.proposal["targets"][:, index]
            active = current.proposal["seen"][:, index]
            for phase in subset:
                schedule = planned(current.months, phase, instructions, active)
                expected, amount, paid, version = current.reference[uid, phase, delay]
                for initial, maximum in BUDGETS:
                    prefix = [tier, phase, delay, uid, initial, maximum, year, omit]
                    key = uid, phase, initial, maximum
                    first = None
                    for chain in [0, 1] if not omit else [0]:
                        if chain and key in disabled:
                            continue
                        tag = [*prefix, chain]
                        start = capital.get(key, initial) if chain else initial
                        try:
                            if chain and year == 2023:
                                if key in disabled:
                                    continue
                                assert first is not None
                                curve, row, months = first
                            else:
                                curve, row, months = scored(current, schedule, params, delay, start, maximum)
                        except Shortfall as error:
                            errors.append([*tag, str(error)])
                            if chain or year == 2023:
                                disabled.append(key)
                            if maximum == 10000 and not chain:
                                raise
                            continue
                        if not chain and year == 2023:
                            first = (curve, row, months)
                        if chain:
                            capital[key] = row[1]
                        if maximum == 10000 and not chain:
                            np.testing.assert_allclose(curve, expected, atol=1.0e-6, rtol=0)
                            assert row[14] == amount and abs(paid - row[12]) < 1.0e-6
                            controls.append(
                                [*tag, float(abs(curve - expected).max()), float(row[12] - paid), version]
                            )
                        results.append([*tag, *row])
                        coverage.extend([*tag, *m] for m in months)
                        paths.append(curve)
                if pilot:
                    assert len(results[0]) == len((BASE + " " + STATS).split())
                    print(
                        "核对样本", tier, slot, uid, len(results), len(errors), len(controls), len(coverage)
                    )
                    return len(results), len(errors)
        current.quotes.cache_clear()
        month_table.cache_clear()
        del current, schedule
        gc.collect()
        print(tier, delay, year, omit, len(results), len(errors), len(controls), flush=True)
    target = STUDY / f"{tier}-{delay}"
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, fields, rows in (
        ("accounts", STATS, results),
        (
            "histories",
            "月份 小时 净收益 平均持仓 成交数 交易成本 预期持仓笔 最小量或金额受限 增量不足次数 最终绝对偏离 实际目标金额",
            coverage,
        ),
        ("exceptions", "原因", errors),
        ("verified", "逐时最大差 交易成本差 原始证据", controls),
    ):
        file = target / (name + ".csv")
        labels = (BASE + " " + fields).split()
        assert all(len(v) == len(labels) for v in rows)
        write_csv(file, labels, rows)
        files[file.name] = digest(file)
    assert len(controls) == 60
    output = target / "hours.npz"
    buffer = np.concatenate(paths)
    index = np.cumsum([0] + [len(p) for p in paths])
    if output.exists():
        with np.load(output, allow_pickle=False) as stored:
            np.testing.assert_allclose(buffer, stored["values"], rtol=0.0, atol=1.0e-9)
            assert np.array_equal(index, stored["offsets"])
    else:
        np.savez_compressed(output, values=buffer, offsets=index)
    files[output.name] = digest(output)
    frozen(
        target / "summary.json",
        dict(
            design=PLAN,
            program=digest(Path(__file__)),
            execution=digest(SOURCE / "allocation_scale.py"),
            paths=len(results),
            errors=len(errors),
            data=files,
        ),
    )
    return len(results), len(errors)


def main(n, style):
    assert 1 <= n <= 5 and style in ("test", "full")
    proof = ROOT / "capacity-check.json"
    assert digest(proof) == PLAN
    spec = read(proof)
    assert all(digest(Path(k)) == v for k, v in spec["sources"].items())
    if style == "test":
        print(process(("regular", 0, True)))
        return
    jobs = [
        (tier, slot, False)
        for tier in ("regular", "pressure")
        for slot in range(3 if tier == "regular" else 2)
    ]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(process, jobs))
    print("完成", sum(v[0] for v in parts), "异常", sum(v[1] for v in parts))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
