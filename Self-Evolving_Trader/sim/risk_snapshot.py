from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import fmean
import time

from sim.study_snapshot import require, table, number
from sim.group_ledger import read, frozen
from sim.regime_observation import digest

AMOUNTS = (1000, 2000, 2500, 3500, 5000, 7500, 10000)
LAGS = (180, 600)
STRATEGIES = {
    13: "不调权",
    52: "六组分别调权",
    53: "提高调仓门槛",
    105: "降低调权幅度",
    152: "按双侧成交能力调权",
}


def same(a, b):
    require(abs(a - b) <= 1.0e-6, "账户与分项金额不符")


def histograms(rows):
    group = defaultdict(dict)
    for row in rows:
        cap = int(row["上限"])
        delay = int(row["延迟"])
        mode = row["样本"]
        sample = mode, int(row["开始年"]), int(row["开始月"])
        series = group[cap, delay]
        require(sample not in series, "重复的账户时段")
        period = int(row["小时"])
        nav = number(row["期末"])
        start = int(row["起始"])
        end = int(row["截止"])
        peak = int(row["最高时点"])
        low = int(row["低点"])
        window = int(row["窗口小时"])
        require(
            end - start == period * 3600 and start <= peak <= low <= end and start <= window <= end - 3600,
            "时段超出回放范围",
        )
        require(period > 0 and nav > 0, "无效的现金或回放长度")
        rate = number(row["每小时"])
        same((nav - 10000.0) / period, rate)
        series[sample] = dict(
            start=start,
            end=end,
            rate=rate,
            draw=number(row["回撤"]),
            peak=peak,
            low=low,
            hour=number(row["最差小时"]),
            event=window,
            day=number(row["最差日"]),
            month=number(row["最差月"]),
            gap=int(row["缺少分钟"]),
            recover=number(row["恢复小时"]),
            loss=number(row["初始亏损"]),
        )
    expected = {("滚动", y, m) for y in range(2023, 2026) for m in range(1, 13)}
    ordinary = [("原名单", 2023, 1), ("末年替换", 2023, 1), ("早期", 2022, 1)]
    require(set(group) == {(v, d) for v in AMOUNTS for d in LAGS}, "仓位和延迟组合不齐")
    results = []
    for (cap, delay), series in sorted(group.items()):
        require(set(series) == expected.union(ordinary), "开始月份或压力对照不齐")
        rolling = [series[s] for s in sorted(expected)]
        full, alt, early = [series[k] for k in ordinary]
        require(
            full["start"] == alt["start"]
            and full["end"] == alt["end"]
            and full["end"] - full["start"] == 34896 * 3600,
            "四年数据没有对齐",
        )
        require(
            all(a["end"] - a["start"] in (365 * 86400, 366 * 86400) for a in rolling), "滚动回放不足完整年度"
        )
        results.append(dict(cap=cap, delay=delay, full=full, alternate=alt, early=early, rolling=rolling))
    return results


def historical(root):
    directory = root / "start-risk-84"
    ref = read(directory / "proof.json")
    require(ref["plan"] == digest(directory.with_suffix(".json")), "历史方案摘要不符")
    require(not table(directory, "failures.csv", ref["files"]), "仓位回放有未完成账户")
    rows = table(directory, "profiles.csv", ref["files"])
    series = histograms(rows)
    base = root / "absolute-83"
    info = read(base / "proof.json")
    require(info["plan"] == digest(base.with_suffix(".json")), "联合检验方案摘要不符")
    methods = table(base, "limits.csv", info["files"])
    primary = [
        r
        for r in methods
        if r["试验"] == "monthly-selection-74"
        and int(r["编号"]) == 3
        and int(r["复投"]) == 0
        and number(r["参与率"]) == 0.01
        and int(r["递补"]) == 0
        and int(r["高成本"]) == 0
    ]
    require(len(primary) == 1, "缺少原名单的主策略")
    target = primary[0]
    center = fmean(row["full"]["rate"] for row in series if row["cap"] == 10000)
    same(center, number(target["每小时"]))
    bounds = number(target["最低联合下限"])
    require(bounds <= center, "联合下限大于历史均值")
    return dict(
        accounts=series,
        daily=dict(
            rate=center,
            bound=bounds,
            positive=int(float(target["盈利月"])),
            withoutTop=number(target["去十日"]),
            count=info["columns"],
            draws=info["draws"],
        ),
        evidence=[digest(directory / "proof.json"), digest(base / "proof.json")],
    )


def incident(root):
    spot = root / "decline-85"
    ref = read(spot / "proof.json")
    require(ref["registered"] == digest(spot.with_suffix(".json")), "复盘方案摘要不符")
    summary = table(spot, "overview.csv", ref["files"])
    legs = table(spot, "assets.csv", ref["files"])
    anchor = int(read(spot.with_suffix(".json"))["design"]["窗口"])
    results = []
    for cap in (1000, 2500, 5000, 10000):
        for delay in LAGS:
            for start in (1, 7, 10):

                def pick(r):
                    return (
                        int(r["上限"]) == cap
                        and int(r["延迟"]) == delay
                        and int(r["开始月"]) == start
                        and int(r["小时"]) == 1
                    )

                rows = [r for r in summary if pick(r)]
                assets = [r for r in legs if pick(r)]
                require(
                    len(rows) == 1 and len(assets) == len({r["合约"] for r in assets}) == 20,
                    "风险时段的合约拆分不齐",
                )
                record = rows[0]
                net = number(record["净收益"])
                balance = number(record["期初"])
                same(balance + net, number(record["期末"]))
                same(sum(number(r["净收益"]) for r in assets), net)
                contributions = [
                    dict(
                        name=r["合约"],
                        position=number(r["初始名义"]),
                        change=number(r["涨跌"]),
                        gain=number(r["净收益"]),
                    )
                    for r in assets
                ]
                results.append(
                    dict(
                        cap=cap,
                        delay=delay,
                        at=anchor,
                        start=record["开始年"] + "-" + str(start).zfill(2),
                        before=balance,
                        net=net,
                        pct=number(record["收益率"]),
                        legs=sorted(contributions, key=lambda r: r["gain"]),
                    )
                )
    return results


def forward(folder, through):
    trial = folder / "trial.json"
    signed = read(trial)
    begin = int(signed["first"])
    end = int(signed["stop"])
    require(
        begin <= through <= end
        and (through - begin) % 3600 == 0
        and end - begin == 6 * 3600
        and signed["paper"] is True
        and signed["issued"] < begin * 1000,
        "六组轮换的封存时间无效",
    )
    started = (through - begin) // 3600
    result = dict(start=begin, stop=end, hours=started, accounts=[], trial=digest(trial))
    if not started:
        return result
    batch = folder / "outcomes" / str(through)
    record = read(batch / "report.json")
    require(
        record["through"] == through
        and record["trial"] == result["trial"]
        and len(record["links"]) == started,
        "结算时段与试验方案不符",
    )
    for i, link in enumerate(record["links"]):
        boundary = begin + i * 3600
        path = folder / "witness" / f"{boundary}.json"
        witness = read(path)
        require(
            link["through"] == boundary + 3600
            and link["receipt"] == digest(path)
            and witness["at"] == boundary
            and witness["received"] < boundary * 1000
            and witness["decision"] == digest(folder / "decisions" / f"{boundary}.json")
            and witness["trial"] == result["trial"],
            "事前决策记录不符",
        )
    metadata = record["tables"]
    grouped = defaultdict(list)
    hours = table(batch, "hours.csv", metadata)

    def identity(row):
        return int(row["模型"]), int(row["延迟"]), int(row["复投"])

    for row in hours:
        grouped[identity(row)].append(row)
    expected = {(model, lag, invest) for model in STRATEGIES for lag in (0, 180, 600) for invest in (0, 1)}
    require(set(grouped) == expected, "缺少六组轮换的模拟账户")
    seen = set()
    for row in table(batch, "summary.csv", metadata):
        key = identity(row)
        model, delay, reinvest = key
        require(key in expected and key not in seen and int(row["小时"]) == started, "重复或不完整的模拟汇总")
        seen.add(key)
        rows = sorted(grouped[key], key=lambda v: int(v["起点"]))
        require(len(rows) == started, "模拟小时数不匹配")
        cash = 10000.0
        moving = 0
        times = []
        for i, h in enumerate(rows):
            require(int(h["起点"]) == begin + i * 3600, "模拟时间不连续")
            same(number(h["期初"]), cash)
            gain = number(h["净收益"])
            same(
                gain,
                sum(number(h[s]) for s in ("行情", "时点", "价差滑点", "手续费", "资金费", "退出准备变动")),
            )
            cash += gain
            same(number(h["期末"]), cash)
            moving += int(h["成交差异"])
            times.append(
                dict(
                    through=begin + 3600 * (i + 1),
                    net=gain,
                    change=number(h["增量"]),
                    fees=number(h["手续费"]),
                    market=number(h["行情"]),
                    timing=number(h["时点"]),
                    impact=number(h["价差滑点"]),
                    funding=number(h["资金费"]),
                    reserve=number(h["退出准备变动"]),
                )
            )
        same(cash, number(row["期末"]))
        same(cash - 10000.0, number(row["净收益"]))
        same((cash - 10000.0) / started, number(row["每小时净收益"]))
        same(sum(v["change"] for v in times), number(row["增量"]))
        require(moving == int(row["成交差异"]), "成交差异与明细不符")
        result["accounts"].append(
            dict(
                code=model,
                label=STRATEGIES[model],
                delay=delay,
                reinvest=reinvest,
                net=cash - 10000.0,
                rate=number(row["每小时净收益"]),
                difference=number(row["增量"]),
                changed=moving,
                missing=int(row["未完成"]),
                held=number(row["总敞口"]),
                series=times,
            )
        )
    require(expected == seen, "汇总缺少模拟账户")
    controls = {(r["delay"], r["reinvest"]): r for r in result["accounts"] if r["code"] == 13}
    for row in result["accounts"]:
        baseline = controls[row["delay"], row["reinvest"]]
        same(row["net"] - baseline["net"], row["difference"])
        for a, b in zip(row["series"], baseline["series"], strict=True):
            same(a["net"] - b["net"], a["change"])
    return result


def protection(root):
    base = root / "shock-orders-87"
    proof = read(base / "proof.json")
    require(
        proof["study"] == digest(base.with_suffix(".json"))
        and proof["basis"] == digest(root / "start-risk-84" / "proof.json"),
        "保护方案与原资金记录不符",
    )
    require(not table(base, "invalid.csv", proof["files"]), "存在尚未完成的保护方案")
    groups = table(base, "performance.csv", proof["files"])
    samples = table(base, "events.csv", proof["files"])
    records = []
    for amount in (2500, 10000):
        for lag in LAGS:
            scope = [r for r in groups if int(r["上限"]) == amount and int(r["延迟"]) == lag]
            focus = [
                r
                for r in samples
                if int(r["上限"]) == amount and int(r["延迟"]) == lag and int(r["开始月"]) == 7
            ]
            for rule in (0, 1, 2, 7, 10):
                for wait in (1,) if rule == 0 else (1, 3, 10):

                    def choose(r):
                        return int(r["行动"]) == rule and int(r["等待"]) == wait

                    selected = [r for r in scope if choose(r)]
                    main = [r for r in selected if r["样本"] == "原名单"]
                    prior = [r for r in selected if r["样本"] == "早期"]
                    require(len(main) == len(prior) == 1, "保护方案的分期结果不完整")
                    tracks = [r for r in focus if choose(r)]
                    at = {int(r["相对分钟"]): number(r["估值"]) for r in tracks}
                    require(
                        len(at) == len(tracks) == 20 and {-26, 0, 60, 360, 1440}.issubset(at),
                        "指定事件的分钟记录不完整",
                    )
                    record = main[0]
                    records.append(
                        dict(
                            cap=amount,
                            delay=lag,
                            action=rule,
                            wait=wait,
                            rate=number(record["每小时"]),
                            gain=number(record["增量"]),
                            other=number(record["去急跌月增量"]),
                            early=number(prior[0]["增量"]),
                            draw=number(record["回撤"]),
                            path=sorted(at.items()),
                        )
                    )
    return records


def publish(folder, through):
    require(through % 3600 == 0 and through <= int(time.time()), "复核截止时间无效")
    root = folder / "settled/factor-study/iteration/minute-fills/pressure-gain"
    record = dict(
        through=through,
        history=historical(root),
        incident=incident(root),
        protection=protection(root),
        forward=forward(folder / "live/six-rotation", through),
    )
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    filename = folder / "live" / "risk-board" / f"{through}.json"
    frozen(filename, dict(data=encoded, checksum=sha256(encoded.encode()).hexdigest()))
    print("风险核验", through, digest(filename), len(record["forward"]["accounts"]))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("through", type=int)
    options = cli.parse_args()
    publish(options.folder, options.through)


if __name__ == "__main__":
    main()
