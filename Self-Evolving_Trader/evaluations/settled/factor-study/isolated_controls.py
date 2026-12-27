from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
import sys, csv, math
import numpy as np
from sim.execution_prices import Pricing
from matched_fills import Bounded, trace_matched, LIMIT, ExtraClosing
from sim.rate_audit import trace_offset, write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from minute_table import OUT, RULE, SIGNATURE
from neutral_complete import overlay, NAMES, HOME as EARLY
from rollover_trial import source
from assemble import ROOT

PROGRAMS = ("原公式", "复核空头", "复核空头和持仓", "只加持仓")
TAGS = ("固定", "复投")


def expected(year, omit, stage):
    if stage == 2:
        assert year == 2026
        with (EARLY / "results.csv").open(encoding="utf-8-sig") as f:
            return {
                (r[1], r[4], int(r[3])): float(r[6])
                for r in list(csv.reader(f))[1:]
                if int(r[0]) == int(omit) and r[2] == "补充持仓资料" and r[5] == "常规"
            }
    if omit:
        with (ROOT / "yearless3.csv").open(encoding="utf-8-sig") as f:
            return {(r[0], r[1], int(r[2])): float(r[6]) for r in list(csv.reader(f))[1:] if int(r[3]) == 0}
    with (ROOT / "entry-annual.csv").open(encoding="utf-8-sig") as f:
        return {
            (r[0], r[2], int(r[3])): float(r[6])
            for r in list(csv.reader(f))[1:]
            if r[1] == str(year) and r[4] == "常规"
        }


def generate(args):
    year, omit, k, stage, phase_stride, rounds, branch = args
    base = NAMES[k]
    group = base.removeprefix("confirm-") if stage in (0, 3) else base
    reference = expected(year, omit, 0)
    roots, model, months, match, first, last = source(year, omit, group)
    hours = (last - first) // 3600
    assert hours % 24 == 0
    prepared = []
    for m in months:
        if stage in (2, 3):
            inputs, _ = overlay(m, group)
            m = replace(m, neutral={group: inputs[2]})
        prepared.append(m)
    sample = ExtraClosing()
    summary = []
    earnings = []
    assets = []
    absent = []
    for phase in phase_stride:
        schedule = {m.start: (m.view.panel.symbols, *m.plan(group, phase, 1)) for m in prepared}

        baseline = {m.start: (m.view.panel.symbols, *m.plan(group, phase, 1)) for m in months}

        def original(view, start):
            idx = int(view.panel.time[start - phase])
            symbols, weights, step = baseline[idx]
            assert symbols == view.panel.symbols and step == 6
            return weights, step

        def plan(view, start):
            when = int(view.panel.time[start - phase])
            names, target, j = schedule[when]
            assert names == view.panel.symbols and j == 6
            return target, j

        for cap in TAGS:
            settings = dict(model, reinvest=cap == "复投")
            raw, _, _ = trace_offset(roots, settings, first, last, plan, None, None, phase)
            estimate = sum(r[1] for r in raw) / hours
            original_rows, _, _ = trace_offset(roots, settings, first, last, original, None, None, phase)
            original_mean = math.fsum(x[1] for x in original_rows) / hours
            assert abs(original_mean - reference[group, cap, phase]) < 1.0e-6, (
                year,
                omit,
                group,
                cap,
                phase,
                estimate,
                reference[group, cap, phase],
            )
            for lag in rounds:
                if branch == "bounded-single":
                    engine = Bounded(lag, settings["scenario"]["costs"])
                    ledger, trades, contribution = trace_matched(
                        roots, settings, first, last, plan, engine, phase
                    )
                else:
                    engine = Pricing(sample, settings["scenario"]["costs"], lag, 20.0)
                    ledger, trades, contribution = trace_offset(
                        roots, settings, first, last, plan, None, engine, phase
                    )
                assert len(ledger) == hours and len(engine.records) == len(trades)
                net = np.array([r[1] for r in ledger])
                nav = 10000.0 + np.r_[0.0, net.cumsum()]
                dd = 1 - nav / np.maximum.accumulate(nav)
                assert nav.min() > 0 and abs(net.sum() - math.fsum(contribution.values())) < 1.0e-6
                by_day = net.reshape(-1, 24).sum(1)
                key = [year, int(omit), base, PROGRAMS[stage], phase, cap, lag]
                for trade in engine.messages if branch == "bounded-single" else engine.missing:
                    absent.append([*key, *trade])
                status = [
                    (engine.tally if branch == "bounded-single" else engine.counts)[name]
                    for name in ("minute", "extended", "close", "expired", "estimated")
                ]
                assert sum(status) == len(engine.records)
                commission = math.fsum(x[4] for x in trades)
                funding = math.fsum(x[5] for x in ledger)
                exposure = math.fsum(x[3] for x in ledger) / hours
                summary.append(
                    [
                        *key,
                        hours,
                        estimate,
                        net.mean(),
                        net.sum(),
                        100 * dd.max(),
                        commission,
                        funding,
                        exposure,
                        len(trades),
                        *status,
                        0.0 if branch == "bounded-single" else engine.totals["estimated"],
                        int(engine.tally["部分"]) if branch == "bounded-single" else 0,
                        int(engine.tally["未成交"]) if branch == "bounded-single" else 0,
                    ]
                )
                earnings.append(by_day)
                for sym, pnl in contribution.items():
                    assets.append([*key, sym, pnl])
        print(year, omit, k, stage, phase, len(summary), len(absent), flush=True)
    return summary, earnings, assets, absent


def run(year, branch):
    certificate = read(OUT / f"verified-{year}.json")
    assert certificate["method"] == SIGNATURE and certificate["issues"] == 0
    assert year == 2026 and branch == "bounded-single"
    planfile = OUT / "isolated-neutral.json"
    assert digest(planfile) == "8e1f1d8d6fb0fe85dbc0c5b9e8f068fbbd5f2c20cd5cba426b2757a5566d6911"
    assert all(digest(OUT / f) == x for f, x in read(planfile)["sources"].items())
    jobs = [
        (year, omit, k, stage, range(6), RULE["times"], branch)
        for omit in ((False, True) if year == 2026 else (False,))
        for k in range(2)
        for stage in [3]
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        all_runs = list(pool.map(generate, jobs))
    rows, days, coins, missing = [sum((block[k] for block in all_runs), []) for k in range(4)]
    folder = OUT / f"{branch}-{year}"
    folder.mkdir(exist_ok=True)
    assert (
        len(rows)
        == len(set(tuple(r[:7]) for r in rows))
        == sum(len(job[4]) * 2 * len(job[5]) for job in jobs)
    )
    keys = ["年度", "排除LAB", "组合", "方案", "启动", "仓位", "延迟"]
    write_csv(
        folder / "results.csv",
        [
            *keys,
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
        ],
        rows,
    )
    write_csv(folder / "coins.csv", [*keys, "合约", "净收益"], coins)
    write_csv(
        folder / "gaps.csv",
        [*keys, "时间", "合约", "原持仓", "目标", "成交后", "成交数量", "参考价", "状态", "资金限制"]
        if branch == "bounded-single"
        else [*keys, "时间", "合约", "数量", "参考价"],
        missing,
    )
    np.savez_compressed(folder / "daily.npz", values=np.stack(days))
    files = {f: digest(folder / f) for f in ("results.csv", "coins.csv", "gaps.csv", "daily.npz")}
    frozen(
        folder / "proof.json",
        dict(
            inputs=digest(OUT / f"verified-{year}.json"),
            criteria=digest(planfile),
            sources=files,
            policies=len(rows),
            affected=len(missing),
            execution_time=LIMIT["terminal"],
        ),
    )
    print("年度复核", year, len(rows), len(missing), sum(r[15] for r in rows))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
