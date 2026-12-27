from __future__ import annotations
import sys, hashlib, csv, math
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv, trace_offset
from sim.basket import utc
from minute_table import OUT, RULE, SIGNATURE, month_table
from neutral_complete import overlay, NAMES
from rollover_trial import source
from matched_fills import trace_matched, Shortfall
from ordered_exit import validate, POLICY
from indexed_execution import Indexed
from isolated_controls import PROGRAMS, TAGS


def reference(year):
    table = {}
    for name in ("bounded", "bounded-single"):
        folder = OUT / f"{name}-{year}"
        proof = read(folder / "proof.json")
        assert digest(folder / "results.csv") == proof["sources"]["results.csv"]
        with (folder / "results.csv").open(encoding="utf-8-sig") as f:
            for row in list(csv.reader(f))[1:]:
                k = row[1], row[2], row[3], int(row[4]), row[5]
                if k in table:
                    assert table[k] == float(row[8])
                table[k] = float(row[8])
    return table


def configure(year, omit, group, stage, access):
    if access != "ordered":
        from earlier_model import regenerate

        return regenerate(year, omit, group, stage, "expanded")
    assert year == 2026
    certificate = read(OUT / f"verified-{year}.json")
    assert certificate["method"] == SIGNATURE and certificate["issues"] == 0
    roots, model, months, _, first, last = source(year, omit, group)
    markets = []
    for m in months:
        if stage in (2, 3):
            inputs, _ = overlay(m, group)
            m = replace(m, neutral={group: inputs[2]})
        markets.append(m)
    return roots, model, markets, first, last, month_table


def estimate_run(inputs):
    year, omit, k, stage, phases, delays, access = inputs
    base = NAMES[k]
    group = base.removeprefix("confirm-") if stage in (0, 3) else base
    roots, model, markets, first, last, quote = configure(year, omit, group, stage, access)
    old = reference(year) if access == "ordered" else {}
    hours = (last - first) // 3600
    assert hours % 24 == 0 and model["capital"] == 10000.0
    summary, days, assets, absent, closing, settlements, failures = [], [], [], [], [], [], []
    for phase in phases:
        schedule = {m.start: (m.view.panel.symbols, *m.plan(group, phase, 1)) for m in markets}

        def plan(view, start):
            idx = int(view.panel.time[start - phase])
            symbols, weights, step = schedule[idx]
            assert symbols == view.panel.symbols and step == 6
            return weights, step

        for cap in TAGS:
            settings = dict(model, reinvest=cap == "复投")
            raw, _, _ = trace_offset(roots, settings, first, last, plan, None, None, phase)
            estimate = math.fsum(r[1] for r in raw) / hours
            if old:
                assert abs(estimate - old[str(int(omit)), base, PROGRAMS[stage], phase, cap]) < 1.0e-6
            for lag in delays:
                prices = Indexed(lag, settings["scenario"]["costs"], quote)
                key = [year, int(omit), base, PROGRAMS[stage], phase, cap, lag]
                try:
                    ledger, trades, contribution = trace_matched(
                        roots, settings, first, last, plan, prices, phase
                    )
                except Shortfall as exc:
                    failures.append([*key, str(exc)])
                    continue
                assert len(ledger) == hours and len(prices.records) == len(trades)
                net = np.array([v[1] for v in ledger])
                nav = model["capital"] + np.r_[0.0, net.cumsum()]
                dd = 1 - nav / np.maximum.accumulate(nav)
                assert nav.min() > 0 and abs(net.sum() - math.fsum(contribution.values())) < 1.0e-6
                quantities = [
                    prices.tally[x] for x in ("minute", "extended", "close", "expired", "estimated")
                ]
                assert (
                    sum(quantities) == len(trades)
                    and quantities[4] == 0
                    and quantities[2] == len(prices.closing)
                )
                cost = math.fsum(x[4] for x in trades)
                carry = math.fsum(x[5] for x in ledger)
                exposure = math.fsum(x[3] for x in ledger) / hours
                gross = math.fsum(abs(x[2] * x[3]) for x in prices.records)
                partial = math.fsum(abs(x[3] - x[4]) * x[6] for x in prices.messages)
                spread = math.fsum(x[2] * (x[6] - x[3]) for x in prices.records if x[6] is not None)
                expired = math.fsum(x[7] for x in prices.records if x[4] == "expired")
                payment = 0.0
                for item, trade in zip(prices.records, trades, strict=True):
                    assert item[:4] == trade[:4] and abs(item[7] - trade[4]) < 1.0e-8
                    if item[4] == "expired":
                        settlements.append([*key, *item[:4], item[7]])
                        continue
                    costs = settings["scenario"]["costs"]
                    impact = costs["slippage"] * (
                        1 + math.sqrt(abs(trade[2] * trade[3]) / max(1.0, trade[5] * 0.001))
                    )
                    execution = item[6] * (1 + math.copysign(impact / 10000, trade[2]))
                    payment += abs(trade[2]) * execution * costs["commission"] / 10000
                slippage = cost - expired - spread - payment
                assert slippage >= -1e-7
                stats = [
                    gross,
                    partial,
                    float(net.min()),
                    float(net.max()),
                    float(net.reshape(-1, 24).sum(1).min()),
                    float(net.reshape(-1, 24).sum(1).max()),
                    payment,
                    slippage,
                    spread,
                    expired,
                    hashlib.sha256(repr(prices.records).encode()).hexdigest(),
                ]
                summary.append(
                    [
                        *key,
                        hours,
                        estimate,
                        net.mean(),
                        net.sum(),
                        100 * dd.max(),
                        cost,
                        carry,
                        exposure,
                        len(trades),
                        *quantities,
                        0.0,
                        prices.tally["部分"],
                        prices.tally["未成交"],
                        *stats,
                    ]
                )
                days.append(net.reshape(-1, 24).sum(1))
                assets.extend([*key, s, value] for s, value in contribution.items())
                absent.extend([*key, *x] for x in prices.messages)
                closing.extend([*key, *x] for x in prices.closing)
        print(year, omit, k, stage, phase, len(summary), len(failures), flush=True)
    return summary, days, assets, absent, closing, settlements, failures


def run(year, access):
    validate()
    assert year in (2023, 2024, 2025)
    if access != "ordered":
        from earlier_model import arguments

        jobs, identity = arguments(year, access)
    else:
        jobs = [
            (year, omit, k, stage, range(6), RULE["times"], access)
            for omit in (False, True)
            for k in range(2)
            for stage in range(4)
        ]
        identity = digest(OUT / f"verified-{year}.json")
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executor:
        groups = list(executor.map(estimate_run, jobs))
    rows, days, coins, gaps, closing, expiry, issues = [
        sum([cell[k] for cell in groups], []) for k in range(7)
    ]
    assert len(rows) + len(issues) == sum(len(v[4]) * len(v[5]) * 2 for v in jobs)
    assert len(rows) == len(set(tuple(r[:7]) for r in rows))
    assert sum(r[18] for r in rows) == len(closing) and sum(r[19] for r in rows) == len(expiry)
    directory = OUT / f"{access}-{year}"
    directory.mkdir(exist_ok=True)
    keys = ["年度", "排除LAB", "组合", "方案", "启动", "仓位", "延迟"]
    fields = [
        "小时",
        "预估每小时",
        "复算每小时",
        "净收益",
        "最大回撤%",
        "交易成本",
        "资金费支出",
        "名义持仓",
        "成交笔数",
        "首分钟",
        "延长成交",
        "计划平仓",
        "到期",
        "估价",
        "估价名义额",
        "部分成交",
        "保留原仓",
        "调仓名义额",
        "未成交名义额",
        "最差小时",
        "最佳小时",
        "最差日",
        "最佳日",
        "手续费",
        "冲击",
        "成交时点价差",
        "到期成本",
        "成交摘要",
    ]
    files = {}
    for name, columns, values in [
        ("results", fields, rows),
        ("coins", ["合约", "净收益"], coins),
        (
            "gaps",
            ["时间", "合约", "原持仓", "目标", "成交后", "成交数量", "参考价", "状态", "资金限制"],
            gaps,
        ),
        ("closing", ["时间", "合约", "数量", "成交价", "耗时秒", "名义额", "成本"], closing),
        ("settlement", ["时间", "合约", "数量", "参考价", "成本"], expiry),
        ("issues", ["原因"], issues),
    ]:
        assert all(len(r) == len(keys) + len(columns) for r in values)
        path = directory / (name + ".csv")
        write_csv(path, keys + columns, values)
        files[path.name] = digest(path)
    np.savez_compressed(directory / "daily.npz", values=np.stack(days))
    files["daily.npz"] = digest(directory / "daily.npz")
    frozen(
        directory / "proof.json",
        dict(
            inputs=identity,
            criteria=POLICY,
            policies=len(rows),
            affected=len(gaps),
            issues=len(issues),
            sources=files,
        ),
    )
    print(year, access, len(rows), len(issues), len(gaps), sum(r[15] for r in rows), len(expiry))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
