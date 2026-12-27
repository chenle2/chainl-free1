from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import defaultdict
import math
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.rate_fit import sample, month_edges
from sim.rate_audit import write_csv
from loss_engine import tracked, decompose
from paired_engine import config
from pair_sides import rules
from plan_2022 import NAMES, DEST, validation
from normalized_2022 import HOME, PLAN, TERMS, settlement, FIXED, START, END
from minute_cash_2022 import delivery, Movements, assess
from matched_fills import Shortfall

OUT = HOME / "paths"
LABELS = (
    "base-relative",
    "regime-half",
    "relative-ratio-buffer",
    "ridge-short",
    "ridge-with-buffer-long",
    "selected-long-equal-short",
    "equal-short",
    "equal-long",
)
SPLIT = {"regular": (0, 60, 180), "pressure": (180, 600)}
KEY = "情景 启动 延迟 方案 结算价"
HEADER = "小时 净收益 每小时 最大回撤 最差日 最差小时 平均持仓 平均净持仓 交易成本 资金费净支出 成交数 部分成交 未成交 不足金额 合约终止次数 终止持仓量 终止费用 最低小时净值 最低分钟压力权益 最低权益时点 权益不利时点数 最高持仓权益比 最大月内压力回撤 分钟复算误差 有效调仓时点 缺少调仓数据 方向贡献 选币贡献 仓位贡献 交易成本影响 资金费影响 平仓准备影响"


def verify():
    p = read(DEST / "registry.json")
    assert p["plan"] == PLAN and p["settlement"] == TERMS and p["positions"] == validation()
    assert p["source"] == digest(Path(__file__).with_name("plan_2022.py"))
    assert tuple(p["order"]) == NAMES and all(digest(DEST / f) == k for f, k in p["files"].items())
    assert read(HOME / "exception-review.json")["count"] == 4
    return digest(DEST / "registry.json")


@lru_cache(maxsize=12)
def market(start, end):
    f = DEST / (utc(start)[:7] + ".npz")
    with np.load(f, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    view, n = sample(FIXED, "20", start, end)
    assert n == 960 and list(view.panel.symbols) == list(data["symbols"])
    assert np.array_equal(data["clock"], view.panel.time[n:])
    assert not np.any(data["targets"][~data["seen"]])
    options = list(rules(data))
    paired = [options[k] for k in (3, 4)]
    return view, data, paired


def calendar(name, phase):
    output = []
    for a, b in month_edges(START, END):
        view, info, paired = market(a, b)
        size = len(info["clock"])
        values = np.zeros_like(view.panel.close)
        clocks = np.arange(size)
        if name in LABELS[:2]:
            active = (clocks >= phase) & (clocks % 6 == phase % 6)
            assert np.array_equal(info["schedules"][phase], active.reshape(-1, 6).any(1))
            symbols = info["versions"][phase, LABELS.index(name)]
            values[958 + clocks[active]] = symbols[clocks[active] // 6]
        else:
            assert phase < 6
            if name in LABELS[4:6]:
                matrix, seen = paired[LABELS.index(name) - 4]
            else:
                column = NAMES.index(name)
                matrix, seen = info["targets"][:, column], info["seen"][:, column]
            active = (clocks % 6 == phase) & seen
            values[958 + clocks[active]] = matrix[active]
        assert (
            np.isfinite(values).all()
            and np.max(abs(values)) < 0.250001
            and abs(values).sum(axis=1).max() <= 1.000001
        )
        missing = int(len(range(phase, size, 6)) - active.sum())
        output.append((a, b, view, values, active, missing))
    return output


def one(schedule, params, delay, price, phase):
    venue = Movements(delay, params["scenario"]["costs"])
    capital = 10000.0
    results = []
    tally = []
    gross = 0.0
    totals = defaultdict(float)
    period_count = missed = 0
    signed = 0.0
    for a, b, original, signals, active, skipped in schedule:
        view = delivery(original, price)
        venue.start(view, a, b)
        records, trades, coins, held, values = tracked(
            view, params, a, b, signals, active, venue, phase, capital
        )
        part = decompose(view, held, records, signals, active)
        np.testing.assert_allclose(values.sum(axis=1), part[:, 6], atol=1.0e-6, rtol=0)
        check = assess(view, capital, venue, records, held, price)
        assert len(venue.actions) == len(trades)
        fees = math.fsum(v[4] for v in trades)
        assert abs(fees + part[:, 3].sum() + part[:, 5].sum()) < 1.0e-5
        gross += fees
        capital = records[-1][2]
        for s, v in coins.items():
            totals[s] += v
        results.append(part)
        missed += skipped
        period_count += int(active.sum())
        tally.append(
            [
                *check,
                float(part[:, 6].sum()),
                float(part[:, 9].mean()),
                fees,
                float(part[:, 4].sum()),
                len(trades),
                int(active.sum()),
                skipped,
            ]
        )
        if utc(a)[:7] == "2022-05":
            ts = timestamp("2022-05-12T15:00:00Z")
            loc = (ts - a) // 3600
            j = view.panel.symbols.index("LUNAUSDT")
            signed = float(held[loc - 1, j])
            assert np.max(abs(held[loc:, j])) == 0
            assert not any(
                r[1] == "LUNAUSDT" and r[4] != "expired" and timestamp(r[0]) >= ts for r in venue.records
            )
    curve = np.concatenate(results)
    nav = 10000.0 + np.r_[0.0, curve[:, 6].cumsum()]
    assert (len(nav) - 1) == 8760 and np.isfinite(curve).all()
    assert abs(nav[-1] - capital) < 1.0e-6 and nav.min() > 0
    assert abs(curve[:, 6].sum() - math.fsum(totals.values())) < 1.0e-6
    assert len(venue.delivered) == int(abs(signed) > 1e-7) == venue.tally["expired"]
    if venue.delivered:
        assert abs(venue.delivered[0][2] - signed) < 1e-6
    partial = math.fsum(abs(r[3] - r[4]) * r[6] for r in venue.messages)
    net = curve[:, 6]
    worst = min(tally, key=lambda r: r[1])
    row = [
        len(net),
        net.sum(),
        net.mean(),
        100 * (1 - nav / np.maximum.accumulate(nav)).max(),
        net.reshape(-1, 24).sum(1).min(),
        net.min(),
        curve[:, 9].mean(),
        curve[:, 8].mean(),
        gross,
        -curve[:, 4].sum(),
        len(venue.records),
        venue.tally["部分"],
        venue.tally["未成交"],
        partial,
        len(venue.delivered),
        signed,
        sum(v[-1] for v in venue.delivered),
        nav.min(),
        worst[1],
        worst[2],
        sum(int(bool(r[5])) for r in tally),
        max(r[7] for r in tally),
        max(r[3] for r in tally),
        max(r[9] for r in tally),
        period_count,
        missed,
        *curve[:, :6].mean(0),
    ]
    assert len(row) == len(HEADER.split())
    return net, row, tally, dict(totals), venue.delivered, venue.messages


def job(args):
    tier, chunk, how, prices = args
    stats = []
    monthly = []
    coins = []
    losses = []
    missing = []
    changes = []
    paths = []
    cases = []
    for phase in range(chunk, 72, how):
        for name in LABELS if phase < 6 else LABELS[:2]:
            plan = calendar(name, phase)
            params = config("base-relative" if name in LABELS[4:6] else name, tier)
            assert params["capital"] == 10000 and params["lag_hours"] == 1 and not params["reinvest"]
            for lag in SPLIT[tier]:
                anchored = None
                for price in prices:
                    prefix = [tier, phase, lag, name, price]
                    if anchored is not None and not anchored[4]:
                        cases.append([*prefix, "无期末头寸", anchored[1][1], anchored[1][3], 0.0, 0.0])
                        continue
                    try:
                        outcome = one(plan, params, lag, price, phase)
                    except Shortfall as failure:
                        losses.append([*prefix, str(failure)])
                        if price == prices[0]:
                            break
                        continue
                    net, row, marks, assets, delivery, events = outcome
                    if price == prices[0]:
                        anchored = outcome
                        paths.append(net)
                        stats.append([*prefix, *row])
                        monthly.extend([*prefix, *r] for r in marks)
                        coins.extend([*prefix, s, v] for s, v in assets.items())
                        changes.extend([*prefix, *r] for r in delivery)
                        missing.extend([*prefix, *r] for r in events)
                    assert anchored is not None
                    assert abs(row[15] - anchored[1][15]) < 1.0e-6
                    mark = (timestamp("2022-05-12T15:00:00Z") - START) // 3600
                    np.testing.assert_array_equal(anchored[0][:mark], net[:mark])
                    cases.append(
                        [
                            *prefix,
                            "持有" if delivery else "无期末头寸",
                            row[1],
                            row[3],
                            row[1] - anchored[1][1],
                            row[3] - anchored[1][3],
                        ]
                    )
    print(tier, chunk, len(stats), len(losses), len(cases), len(changes), flush=True)
    return stats, monthly, coins, losses, missing, changes, paths, cases


def main(workers):
    assert 1 <= workers <= 7
    registry = verify()
    OUT.mkdir(exist_ok=True, parents=True)
    prices = settlement()
    tasks = [(tier, i, 12, prices) for tier in SPLIT for i in range(12)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        outputs = list(pool.map(job, tasks))
    stats, monthly, coins, losses, missing, changes, paths, cases = [
        [row for data in outputs for row in data[index]] for index in range(8)
    ]
    assert len(stats) + sum(v[4] == prices[0] for v in losses) == 900
    files = {}
    for name, cols, rows in (
        ("annual", HEADER, stats),
        (
            "months",
            "月份 最低压力权益 最低权益时间 最大月内压力回撤 回撤时点 权益不足时点 最高持仓名义额 最大持仓权益比 风险最高时点 差额 分笔数 当月收益 平均持仓 交易成本 资金费影响 交易数 调仓时点数 缺少调仓数据",
            monthly,
        ),
        ("assets", "合约 净收益", coins),
        ("failures", "缺失原因", losses),
        ("shortfalls", "时间 合约 调仓前数量 目标数量 成交后数量 成交量 价格 原因 限制", missing),
        ("expiry", "终止时间 合约 原持仓 估计价格 成本", changes),
        ("uncertainty", "状态 净收益 回撤 收益差 回撤差", cases),
    ):
        file = OUT / (name + ".csv")
        header = (KEY + " " + cols).split()
        assert all(len(r) == len(header) for r in rows), (name, len(header), len(rows[0]))
        write_csv(file, header, rows)
        files[file.name] = digest(file)
    path = OUT / "hourly.npz"
    array = np.stack(paths)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_allclose(f["net"], array, rtol=0, atol=1.0e-8)
    else:
        np.savez_compressed(path, net=array)
    files[path.name] = digest(path)
    frozen(
        OUT / "manifest.json",
        dict(
            plan=PLAN,
            expiry=TERMS,
            inputs=registry,
            source=digest(Path(__file__)),
            minute=digest(Path(__file__).with_name("minute_cash_2022.py")),
            files=files,
            curves=len(stats),
            missing=len(losses),
        ),
    )
    print("复核", len(stats), len(losses), len(cases), len(changes))


if __name__ == "__main__":
    main(int(sys.argv[1]))
