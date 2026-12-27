from __future__ import annotations

from collections import defaultdict
import csv
import math

from .basket import timestamp, utc
from .group_ledger import read
from .live_table import write
from .loss_attribution import CAUSES


def contracts_at(file):
    groups = defaultdict(list)
    with file.open(encoding="utf-8-sig") as fp:
        for uid, start, end, symbol, net in list(csv.reader(fp))[1:]:
            record = (timestamp(start), timestamp(end), symbol, float(net))
            groups[uid].append(record)
    return groups


def analyze(order, accounts, components, start, end):
    span = (end - start) // 3600
    portfolios = []
    for uid in order:
        strategy = accounts[uid]
        selected = [r for r in strategy["rows"] if r["start"] >= start and r["end"] <= end]
        if not selected or selected[0]["start"] != start or selected[-1]["end"] != end:
            raise ValueError("账户与观察范围不符")
        terms = {k: math.fsum(item["parts"][k] or 0.0 for item in selected) / span for k in CAUSES}
        assets = defaultdict(list)
        for a, b, name, result in components[uid]:
            if start <= a and b <= end:
                assets[name].append(result)
        vector = {s: math.fsum(v) / span for s, v in assets.items()}
        net = math.fsum(x["net"] for x in selected) / span
        if abs(math.fsum(terms.values()) - net) > 1.0e-6 or abs(math.fsum(vector.values()) - net) > 1.0e-6:
            raise ValueError("入选账户的合约与损益贡献不一致")
        portfolios.append(
            dict(
                net=net,
                parts=terms,
                contracts=vector,
                orders=sum(x["trades"] for x in selected),
                gross=math.fsum(x["gross"] * (x["end"] - x["start"]) / (end - start) for x in selected),
                net_exposure=math.fsum(
                    x["signed"] * (x["end"] - x["start"]) / (end - start) for x in selected
                ),
            )
        )
    return portfolios


def difference(rows, n):
    def relative(values):
        return math.fsum(values[:n]) / n - math.fsum(values) / len(values)

    focus = rows[:n]
    terms = {k: relative([r["parts"][k] for r in rows]) for k in CAUSES}
    names = sorted(rows[0]["contracts"])
    if not all(sorted(r["contracts"]) == names for r in rows):
        raise ValueError("比较的合约池不同")
    effect = {s: relative([r["contracts"][s] for r in rows]) for s in names}
    base = math.fsum(r["net"] for r in rows) / len(rows)
    mean = math.fsum(r["net"] for r in focus) / n
    if abs(math.fsum(effect.values()) - (mean - base)) > 1.0e-6:
        raise ValueError("合约差额与组合差额不同")
    negative = min(effect, key=effect.get)
    positive = max(effect, key=effect.get)
    return dict(
        size=n,
        result=mean,
        benchmark=base,
        delta=mean - base,
        unchanged=sum(not r["orders"] for r in focus),
        orders=sum(r["orders"] for r in focus),
        parts=terms,
        assets=effect,
        minimum=negative,
        maximum=positive,
        gross_difference=relative([r["gross"] for r in rows]),
        exposure_difference=relative([r["net_exposure"] for r in rows]),
    )


def link(folder, observations, accounts, contracts):
    details = contracts_at(contracts)
    aggregate = []
    coins = []
    for result in observations:
        if result["status"] != "已核对":
            continue
        t = result["boundary"]
        end = result["through"]
        pool = result["group"]
        membership = read(folder / f"{t}-issued.json")["ranking"][pool]
        rows = analyze(membership, accounts, details, t, end)
        for n, key in ((1, "top"), (5, "five")):
            info = difference(rows, n)
            if abs(info["delta"] - result[key + "_minus_group"]) > 1.0e-6:
                raise ValueError("事前排序与事后解释不一致")
            result[key + "_driver"] = info
            head = [utc(t), utc(end), pool, result["horizon"], n]
            aggregate.append(
                [
                    *head,
                    info["result"],
                    info["benchmark"],
                    info["delta"],
                    info["orders"],
                    info["unchanged"],
                    *[info["parts"][k] for k in CAUSES],
                    info["gross_difference"],
                    info["exposure_difference"],
                ]
            )
            coins.extend([*head, name, value] for name, value in info["assets"].items())
    labels = ["生效 UTC", "截至 UTC", "市场组", "小时数", "选入数量"]
    write(
        folder / "attribution.csv",
        [
            *labels,
            "入选均值",
            "全组均值",
            "相对全组",
            "成交总数",
            "未成交账户数",
            *CAUSES.values(),
            "总仓差额",
            "净仓差额",
        ],
        aggregate,
    )
    write(folder / "contract-diff.csv", [*labels, "合约", "每小时相对全组贡献"], coins)
