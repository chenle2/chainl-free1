from __future__ import annotations

import argparse
from itertools import product
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from position_limits import CONFIGS, arrange, rating
from assemble import ARCHIVE, ROOT, POOLS
from sim.basket import timestamp, utc
from sim.execution_prices import Pricing, SampledPrices
from depth_wait import WaitForDepth
from sim.group_ledger import read
from sim.position_signals import load
from sim.rate_audit import trace_offset, write_csv
from sim.rate_fit import month_edges

E = Path("evaluations")
END = timestamp("2026-12-25")


def prices(start, limit):
    assert limit == 900
    result = WaitForDepth()
    for kind in ("depth-check", "tape-check"):
        for folder in sorted(E.rglob(kind)):
            for file in sorted(folder.glob("*.json")):
                if not utc(start)[:10] <= file.stem[-10:] < utc(END)[:10]:
                    continue
                data = read(file)
                for order in data["orders"]:
                    order["slots"] = {
                        k: v for k, v in order["slots"].items() if v.get("seconds", 30) <= limit
                    }
                result.add(data)
    return result


def verify(folder, start, seconds, lags, tag):
    model = read(folder / "positions-6h" / "model.json")
    assert not model["reinvest"] and model["lag_hours"] == 1 and model["threshold"] == 0.005
    expected = {}
    with (ROOT / "retention-months.csv").open(encoding="utf-8-sig") as f:
        for r in list(csv.reader(f))[1:]:
            if r[4] == "正常" and r[2] == "6":
                expected[r[0], r[1], int(r[3])] = float(r[6])
    missing = defaultdict(dict)
    details = []
    rows = []
    summary = []
    tape = prices(start, seconds)
    original = SampledPrices()
    original.depth = tape.depth
    original.tape = tape.tape
    witnessed = []
    buffers = {}
    for policy, phase in product(("标准", "偏移0.25"), range(6)):
        spacing = 6
        for lag in lags:
            totals = np.zeros(8)
            levels = []
            for begin, end in month_edges(start, END):
                period = utc(begin)[:7]

                def plan(view, first):
                    if begin not in buffers:
                        inputs = load(ARCHIVE, view.panel)
                        buffers[begin] = rating(view.panel, view.live, inputs)
                    return arrange(*buffers[begin], spacing, first - 2, *CONFIGS[policy]), spacing

                if lag == 0:
                    raw, _, _ = trace_offset(POOLS, model, begin, end, plan, None, None, phase)
                    np.testing.assert_allclose(
                        sum(x[1] for x in raw), expected[period, policy, phase], atol=1.0e-6
                    )
                location = len(tape.extra)
                fill = Pricing(tape, model["scenario"]["costs"], lag, 20.0)
                seq, orders, choices = trace_offset(POOLS, model, begin, end, plan, None, fill, phase)
                if len(tape.extra) > location:
                    assert len(tape.extra) == location + 1
                    extra = tape.extra[-1]
                    first = Pricing(original, model["scenario"]["costs"], lag, 20.0)
                    ref, baseline, _ = trace_offset(POOLS, model, begin, end, plan, None, first, phase)
                    assert len(ref) == len(seq) and len(first.records) == len(baseline)
                    assert any(d[0] == extra[0] and d[1] == extra[1] for d in first.missing)
                    witnessed.append(
                        [
                            policy,
                            phase,
                            period,
                            *extra,
                            len(first.missing),
                            sum(r[1] for r in ref),
                            sum(r[1] for r in seq),
                        ]
                    )
                assert len(seq) == (end - begin) // 3600 and len(orders) == len(fill.records)
                details.append(
                    [
                        period,
                        policy,
                        phase,
                        lag,
                        *[fill.counts[name] for name in ("book", "tape", "extended", "estimated", "expired")],
                    ]
                )
                total = sum(x[1] for x in seq)
                assert abs(sum(choices.values()) - total) < 1.0e-6
                values = np.r_[model["capital"], [x[2] for x in seq]]
                high = np.maximum.accumulate(values)
                loss = max(1 - values / high) * 100
                slots = [
                    timestamp(x[5]) - timestamp(x[0])
                    for x in fill.records
                    if x[5] and timestamp(x[0]) % 3600 == 0
                ]
                if not slots or min(slots) < lag:
                    raise ValueError("成交时刻不符合约定")
                for when, symbol, size, ref in fill.missing:
                    parent = symbol + "_" + when[:10]
                    key = (when, size > 0)
                    if key not in missing[parent] or abs(missing[parent][key][3]) < abs(size):
                        missing[parent][key] = [f"positions-{spacing}h", when, symbol, size, ref]
                result = [
                    len(seq),
                    expected[period, policy, phase],
                    total,
                    len(orders),
                    len(fill.missing),
                    sum(t[4] for t in orders),
                    sum(t[5] for t in seq),
                    float(sum(v[3] for v in seq)),
                ]
                rows.append([period, policy, phase, lag, seconds, *result, loss, max(slots)])
                totals += np.array(result)
                levels.append(loss)
            n = totals[0]
            summary.append(
                [
                    utc(start),
                    policy,
                    phase,
                    lag,
                    seconds,
                    *totals,
                    np.max(levels),
                    totals[1] / n,
                    totals[2] / n,
                ]
            )
            print(
                policy,
                lag,
                len(levels),
                int(n),
                int(totals[3]),
                int(totals[4]),
                round(totals[2] / n, 6),
                flush=True,
            )
    write_csv(
        ROOT / (tag + "-sources.csv"),
        ["月份", "规则", "启动小时", "延迟秒", "盘口", "聚合成交", "延迟补足", "估算", "退市处理"],
        details,
    )
    write_csv(
        ROOT / (tag + "-wait.csv"),
        [
            "调仓规则",
            "第一个小时",
            "月份",
            "委托时点",
            "合约",
            "数量",
            "设定延迟秒",
            "匹配时点",
            "额外等待秒",
            "盘口档位",
            "该档可供量",
            "价格",
            "成交量5%",
            "来源摘要",
            "原窗口估价笔数",
            "原估价月净收益",
            "新月净收益",
        ],
        witnessed,
    )
    fields = [
        "调仓规则",
        "月初首笔小时",
        "延迟秒数",
        "最长匹配秒数",
        "自然小时",
        "成本模型净收益",
        "成交复核净收益",
        "成交次数",
        "未匹配数",
        "交易成本",
        "资金费支出",
        "名义持仓累计",
    ]
    write_csv(ROOT / (tag + "-monthly.csv"), ["月份", *fields, "最大回撤 %", "最迟匹配秒数"], rows)
    write_csv(
        ROOT / (tag + ".csv"), ["起点", *fields, "最差月内回撤 %", "原模型每小时", "成交复核每小时"], summary
    )
    base = E / "settled/carry-share/execution"
    (base / (tag + ".json")).write_text(json.dumps({k: list(v.values()) for k, v in missing.items()}))
    print(
        "trial",
        len(summary),
        sum(r[8] for r in summary),
        sum(r[9] for r in summary),
        len(missing),
        sum(map(len, missing.values())),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("--start", type=timestamp, default="2026-01-01")
    cli.add_argument("--seconds", type=int, default=300)
    cli.add_argument("--lags", type=int, nargs="+", default=[0, 60, 180])
    args = cli.parse_args()
    verify(E / "live/disparity", args.start, args.seconds, args.lags, args.label)
