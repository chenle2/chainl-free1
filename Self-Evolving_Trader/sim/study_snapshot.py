from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import fmean
import math

import numpy as np

from sim.group_ledger import read, frozen
from sim.regime_observation import digest


STRATEGIES = {
    9: "基础轮换",
    25: "三组即时调权",
    43: "三组六小时均值",
    52: "六组分别调权",
    53: "六组提高调仓门槛",
}
DETAILS = {
    9: "三组共享资金，每两小时更新一组，同方向调整门槛为组合预算的 1%。",
    25: "每两小时合并三组目标，再按近一天合约成交量与未平仓量的比值调整空头，调整门槛 1%。",
    43: "每两小时合并三组目标，以之前六个整点的平均对数比值调整空头，调整门槛 2%。",
    52: "每组先按当前可用指标调整空头，再合并六组目标，每小时更新，调整门槛 1%。",
    53: "每组先调权，再合并六组目标，每小时更新，调整门槛 1.5%。",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspected(path, expected):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == expected, "复核文件摘要与登记不一致")
    return content


def table(root, name, references):
    data = inspected(root / name, references[name])
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def number(x):
    value = float(x)
    require(math.isfinite(value), "账户金额无效")
    return value


def fold_calendar(parts, edges, continuous):
    records = sorted(parts, key=lambda x: (int(x[1]["年"]), int(x[1]["区段"])))
    peak = 10000.0
    previous = None
    balance = 10000.0
    total = 0.0
    count = 0
    worst = 0.0
    draw = 0.0
    day = 0.0
    size = 0.0
    for idx, row in records:
        initial = number(row["期初"])
        require(abs(initial - (balance if continuous else 10000.0)) < 1.0e-5, "复盘起始资金未衔接")
        balance = number(row["期末"])
        length = int(row["小时"])
        total += balance - initial
        count += length
        size += length * number(row["平均持仓"])
        draw = max(draw, number(row["分钟回撤"]))
        worst = min(worst, number(row["最差小时"]))
        day = min(day, number(row["最差日"]))
        if continuous:
            draw = max(draw, 100.0 * (1.0 - number(row["最低净值"]) / peak))
            peak = max(peak, number(row["最高净值"]))
            if previous is not None:
                worst = min(worst, 100.0 * np.min(edges[idx, :60] / previous - 1.0))
            previous = edges[idx, -60:]
    require(count > 0, "缺少观察小时")
    return dict(hours=count, rate=total / count, draw=draw, hour=worst, day=day, exposure=size / count)


def historical(root):
    directory = root / "attribution-66"
    proof = read(directory / "proof.json")
    require(proof["errors"] == 0, "资金重置回放中有未估值账户")
    periods = table(directory, "periods.csv", proof["files"])
    with np.load(
        io.BytesIO(inspected(directory / "edges.npz", proof["files"]["edges.npz"])), allow_pickle=False
    ) as pack:
        edges = pack["marks"]
    require(
        edges.shape == (len(periods), 120) and np.isfinite(edges).all() and np.min(edges) > 0.0,
        "边界分钟数据异常",
    )
    data = {}
    for i, r in enumerate(periods):
        year, pool, mode = int(r["年"]), int(r["递补"]), r["资金处理"]
        if mode == "年度":
            data[(str(year) + ("-alt" if pool else ""), i)] = r
        if year > 2022 and pool == 0:
            data[(mode, i)] = r
        if year > 2022 and mode == "连续" and (year < 2026 or pool):
            data[("递补", i)] = r
    groups = defaultdict(list)
    for (key, i), r in data.items():
        groups[(key, int(r["复投"]), int(r["措施"]), int(r["相位"]), int(r["延迟"]))].append((i, r))
    measures = defaultdict(list)
    for (key, capital, variant, phase, delay), items in groups.items():
        result = fold_calendar(items, edges, key in ("连续", "递补"))
        measures[(key, capital, variant)].append(dict(phase=phase, delay=delay, **result))
    output = []
    for (key, capital, variant), values in sorted(measures.items()):
        n = 2 if variant in (52, 53) else 4
        require(len(values) == n and len({v["hours"] for v in values}) == 1, "缺少应有的启动相位或延迟")
        output.append(
            dict(
                period=key,
                wealth=capital,
                code=variant,
                label=STRATEGIES[variant],
                method=DETAILS[variant],
                hours=values[0]["hours"],
                rate=fmean(r["rate"] for r in values),
                exposure=fmean(r["exposure"] for r in values),
                draw=max(r["draw"] for r in values),
                worst=min(r["hour"] for r in values),
                day=min(r["day"] for r in values),
                paths=values,
            )
        )
    require(len(output) == 100, "回放日历尚不完整")
    return output


def attribution(root):
    directory = root / "prior-wealth-67"
    proof = read(directory / "proof.json")
    require(not proof["missed"], "仍有未配对的本金对照")
    pairs = table(directory, "months.csv", proof["files"])
    scope = defaultdict(list)
    for r in pairs:
        if int(r["年"]) == 2022 or int(r["递补"]):
            continue
        scope[(int(r["复投"]), int(r["措施"]))].append(r)
    output = []
    for (wealth, variant), items in sorted(scope.items()):
        hours = sum(int(r["小时"]) for r in items)
        require(hours == 4 * 34896, "配对的小时数不符")
        gross, rules, principal = [
            sum(number(r[k]) for r in items) / hours for k in ("总差", "调整净收益", "本金净收益")
        ]
        require(abs(gross - rules - principal) < 1.0e-6, "交易与本金的影响无法核对")
        monthly = defaultdict(float)
        for r in items:
            monthly[r["年"], r["月"]] += number(r["调整净收益"])
        output.append(
            dict(
                wealth=wealth,
                code=variant,
                gap=gross,
                behavior=rules,
                prior=principal,
                months=sum(x > 0.0 for x in monthly.values()),
            )
        )
    return output


def live_row(key, name, wealth, delay, number_started, net, worst, best, hours, actions, delta):
    require(hours > 0 and worst <= net + 1.0e-7 and net <= best + 1.0e-7, "模拟路径的金额区间不符")
    return dict(
        key=key,
        name=name,
        wealth=wealth,
        delay=delay,
        phases=number_started,
        net=net,
        minimum=worst,
        maximum=best,
        rate=net / hours,
        activity=actions,
        difference=delta,
    )


def real_accounts(live, title, folder, through, extended):
    directory = live / folder
    manifest = read(directory / "trial.json")
    run = directory / "snapshots" / str(through)
    summary = read(run / "report.json")
    require(
        summary["through"] == through
        and manifest["paper"]
        and digest(directory / "trial.json") == summary["cohort" if extended else "trial"],
        "模拟登记或时段不符",
    )
    start = manifest["start"]
    elapsed = (through - start) // 3600
    fields = (
        ("版本", "平均收益", "最低收益", "最高收益", "小时")
        if extended
        else ("方案", "平均净收益", "最差起点", "最佳起点", "已过小时")
    )
    dataset = table(run, "accounts.csv" if extended else "comparison.csv", summary["files"])
    accounts = []
    for row in dataset:
        v = row[fields[0]]
        name = ("s" if extended else "v") + v + "-r0-p0"
        raw = inspected(directory / name / "model.json", manifest["versions"][name])
        label = json.loads(raw)["overlay"]["caption"]
        net = number(row[fields[1]])
        require(
            int(row[fields[-1]]) == elapsed and abs(net / elapsed - number(row["每小时"])) < 1.0e-7,
            "模拟小时收益未对齐",
        )
        accounts.append(
            live_row(
                v,
                label,
                int(row["复投"]),
                manifest["delay"],
                6,
                net,
                number(row[fields[2]]),
                number(row[fields[3]]),
                elapsed,
                int(row["成交数"]),
                None,
            )
        )
    require(len(accounts) * 6 == len(manifest["versions"]), "原模拟分组数不符")
    return dict(
        id=folder,
        title=title,
        start=start,
        through=through,
        finish=manifest["end"],
        records=accounts,
        ledger=digest(run / "report.json"),
        execution="盘口模拟",
        counter="成交数",
    )


def turnover(live, title, folder, through, paired):
    directory = live / folder
    trial = read(directory / "trial.json")
    start = trial["start" if paired else "begin"]
    require(trial["paper"] and start <= through <= trial["end"], "前向模拟时间不在登记范围")
    elapsed = (through - start) // 3600
    meta = dict(
        id=folder,
        title=title,
        start=start,
        through=through,
        finish=trial["end"],
        execution="分钟同向量模拟",
        counter="成交变化" if paired else "成交合约次数",
    )
    if not elapsed:
        return dict(**meta, records=[], ledger=digest(directory / "trial.json"))
    area = directory / "outcomes" / str(through)
    proof = read(area / "report.json")
    require(
        proof["trial"] == digest(directory / "trial.json") and proof["through"] == through, "缺少前向试验回执"
    )
    if paired:
        dataset = table(area, "summary.csv", proof["tables"])
        require(len(dataset) == 24, "持仓周转模拟组缺失")
    else:
        dataset = table(area, "accounts.csv", proof["files"])
        require(len(dataset) == 36, "共享资金模拟组缺失")
    output = []
    for row in dataset:
        if paired:
            key = row["方案"] + "-" + row["强度"]
            caption = (
                ("持续反向退出" if row["方案"] == "36" else "反向增仓退出")
                + " · "
                + ("不调权" if number(row["强度"]) == 0 else "空头权重 " + row["强度"])
            )
            value = number(row["平均净收益"])
            record = live_row(
                key,
                caption,
                int(row["复投"]),
                int(row["延迟"]),
                2,
                value,
                number(row["较差起点"]),
                number(row["较好起点"]),
                elapsed,
                int(row["成交变化"]),
                number(row["相对累计"]),
            )
        else:
            key = row["模型"] + "-" + row["防护"]
            value = number(row["平均净收益"])
            record = live_row(
                key,
                row["说明"],
                int(row["复投"]),
                int(row["延迟"]),
                int(row["独立偏移"]),
                value,
                number(row["最低"]),
                number(row["最高"]),
                elapsed,
                int(row["成交合约"]),
                None,
            )
        require(abs(record["rate"] - number(row["每小时"])) < 1.0e-7, "单位时间结果没有计入相同等待时段")
        output.append(record)
    return dict(**meta, records=output, ledger=digest(area / "report.json"))


def results(live, through):
    return [
        real_accounts(live, "持仓与趋势", "pressure", through, False),
        real_accounts(live, "入场排除与减仓", "pressure-extension", through, True),
        turnover(live, "共享资金与风险控制", "shared-paper", through, False),
        turnover(live, "持仓周转调权", "ratio-paper", through, True),
    ]


def consistency(root):
    d = root / "combined-evidence-65"
    ref = read(d / "proof.json")
    data = table(d, "corrected.csv", ref["files"])
    return dict(
        total=ref["shape"][1],
        draws=ref["draws"],
        valid=len({r["序号"] for r in data if float(r["最低下界"]) > 1.0e-9}),
    )


def publish(folder, through):
    live = folder / "live"
    root = folder / "settled/factor-study/iteration/minute-fills/pressure-gain"
    require(through % 3600 == 0, "截止时刻必须落在整点")
    groups = results(live, through)
    source = dict(
        through=through,
        histories=historical(root),
        ledger=attribution(root),
        checks=consistency(root),
        simulations=groups,
    )
    for row in source["ledger"]:
        rates = {
            x["code"]: x["rate"]
            for x in source["histories"]
            if x["wealth"] == row["wealth"] and x["period"] == "连续"
        }
        require(abs(rates[row["code"]] - rates[9] - row["gap"]) < 1.0e-6, "资金拆分与回放净增量不一致")
    encoded = json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    target = live / "strategy-board" / f"{through}.json"
    frozen(target, dict(data=encoded, checksum=sha256(encoded.encode()).hexdigest()))
    print(target, digest(target), [len(r["records"]) for r in groups])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("through", type=int)
    args = cli.parse_args()
    publish(args.folder, args.through)


if __name__ == "__main__":
    main()
