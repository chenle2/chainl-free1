from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256

from . import iteration_board
from .group_ledger import frozen, read
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table


def categories(rows):
    labels = {
        "计入手续费后转亏": ("计费后转亏", "比较限价、减少换手与继续交易的差额"),
        "计入资金费后转亏": ("资金费后转亏", "比较跨资金费时点和提前退出"),
        "费用合计后转亏": ("费用合计后转亏", "复算开平仓及持仓费用"),
        "调仓时点影响较大": ("执行时点不利", "对照相同数量在不同时间的成交价"),
        "调仓与执行抵消正向行情": ("执行抵消行情收益", "复核成交前后的价格、手续费和退出准备"),
        "持有期间行情不利": ("持有期行情不利", "检验信号失效、缩量和原仓保留"),
    }
    bins = Counter()
    examples = defaultdict(list)
    wallet = set()
    counts = Counter()
    seen = set()
    for v in rows:
        key = v["来源"], v["账户"]
        event = (*key, v["开始"])
        require(event not in seen, "重复的账户收益")
        seen.add(event)
        wallet.add(key)
        counts[v["结果"]] += 1
        if v["结果"] != "亏损":
            continue
        require(number(v["净收益"]) < 0 and int(v["有效"]) == 1, "亏损时点未收齐")
        reason = v["证据"]
        if reason in labels:
            pair = labels[reason]
        elif not int(v["成交数"]):
            pair = ("本期无成交，持仓估值下降", "复核已有仓位的价格变化和退出成本")
        else:
            pair = ("本期有成交，原因待分解", "比较原仓、换仓及延迟成交")
        bins[pair] += 1
        if len(examples[pair]) < 5:
            examples[pair].append([v["来源"], v["账户"], int(v["开始"]), number(v["净收益"])])
    require(sum(bins.values()) == counts["亏损"], "亏损覆盖数量不符")
    return dict(
        arms=len(wallet),
        windows=len(rows),
        gain=counts["盈利"],
        loss=counts["亏损"],
        flat=counts["持平"],
        missing=counts["待核对"],
        factors=[
            dict(reason=k[0], cases=n, action=k[1], examples=examples[k]) for k, n in bins.most_common()
        ],
    )


def statement(venue):
    expected = number(venue["initial"])
    require(expected == 80.0, "资金基准异常")
    require(abs(sum(venue["contributions"].values()) - venue["settled"]) < 1.0e-7, "分项合计异常")
    require(
        abs(venue["priceContribution"] + venue["funding"] - venue["fee"] - venue["settled"]) < 1.0e-7,
        "成交和手续费合计异常",
    )
    if venue["valid"]:
        net = number(venue["net"])
        require(
            abs(venue["nav"] - expected - net) < 1.0e-7
            and abs(net - venue["perHour"] * venue["hours"]) < 1.0e-7,
            "每小时净额不符",
        )
        require(
            abs(sum(venue["perHourParts"].values()) + venue["unrealizedRate"] - venue["perHour"]) < 1.0e-7,
            "净额归属不符",
        )
    for row in venue["orders"]:
        require(row["name"] in ("ENAUSDT", "AKEUSDT") and row["purpose"] in ("流程", "信号"), "试点范围不符")
        require(abs(row["price"] + row["funding"] - row["cost"] - row["net"]) < 1.0e-7, "逐笔费用不符")
    return venue


def price_report(root):
    cost = root / "observed-cost-132"
    proof = read(cost / "proof.json")
    cases = table(cost, "profiles.csv", proof["files"])
    result = []
    for n, rule in [(1, 0), (1.5, 0), (2, 0), (2, 9)]:
        trials = [
            r
            for r in cases
            if number(r["上限"]) == n
            and int(r["规则"]) == rule
            and number(r["费用标志"]) >= 0
            and int(r["起始年"]) == 2023
        ]
        main = [
            r
            for r in trials
            if all(
                number(r[k]) == v
                for k, v in {
                    "剔除": 0,
                    "递补": 0,
                    "入场": 15,
                    "止损等待": 1,
                    "参与": 0.01,
                    "费用标志": 0,
                    "追加成本": 0,
                }.items()
            )
        ]
        require(len(trials) == 432 and len(main) == 1, "缺少压力对照")
        item = main[0]
        net = number(item["净收益"])
        rate = number(item["每小时"])
        require(abs(net - 34896 * rate) < 1.0e-7, "历史收益不一致")
        result.append(
            dict(
                scale=n,
                context=rule,
                net=net,
                rate=rate,
                draw=number(item["回撤"]),
                loss=number(item["最大日损"]),
                worst=min(number(z["净收益"]) for z in trials),
                highDraw=max(number(r["回撤"]) for r in trials),
                tests=len(trials),
            )
        )
    return result


def packet(area, prices):
    evidence = read(area / "proof.json")
    venue = statement(json.loads(inspected(area / "demo.json", evidence["files"]["demo.json"])))
    grouped = categories(table(area, "windows.csv", evidence["files"]))
    require(grouped["arms"] == sum(evidence["counts"].values()), "未覆盖全部账户")
    data = dict(
        through=evidence["through"],
        asof=evidence["available"],
        verified=digest(area / "proof.json"),
        coverage=grouped,
        venue=venue,
        costed=prices,
        paper=True,
    )
    return data


def publish(root, label):
    require(re.fullmatch("[a-z0-9-]{1,40}", label), "样本名称异常")
    data = packet(
        root / "live/feedback" / label / "results",
        price_report(root / "settled/factor-study/iteration/minute-fills/pressure-gain"),
    )
    path = root / "live/feedback-board" / f"{data['asof']}.json"
    if path.exists():
        existing = inspect_board(path)
        require(all(existing.get(k) == v for k, v in data.items()), "已发布的账户快照与本次输入不同")
        return path
    iteration = iteration_board.snapshot(root, data["asof"])
    if iteration is not None:
        data["iteration"] = iteration
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    require(
        all(
            k not in encoded
            for k in ("private_key", "apiKey", "clientOrderId", "orderId", "signature=", "PRIVATE KEY")
        ),
        "包含未允许字段",
    )
    checksum = sha256(encoded.encode()).hexdigest()
    frozen(path, dict(checksum=checksum, data=encoded))
    return path


def inspect_board(file):
    require(not file.is_symlink() and file.is_file() and file.stat().st_size < 450000, "未找到可用反馈")
    outer = read(file)
    body = outer["data"]
    require(sha256(body.encode()).hexdigest() == outer["checksum"], "反馈内容有变化")
    value = json.loads(body)
    require(
        value["paper"] is True
        and str(value["asof"]) == file.stem
        and value["through"] * 1000 <= value["asof"],
        "反馈时点未通过",
    )
    statement(value["venue"])
    if "iteration" in value:
        iteration_board.validate(value["iteration"])
    cov = value["coverage"]
    require(cov["gain"] + cov["loss"] + cov["flat"] + cov["missing"] == cov["windows"], "反馈样本未核对")
    require(sum(c["cases"] for c in cov["factors"]) == cov["loss"], "原因分组未核对")
    require(all(math.isfinite(number(x["rate"])) for x in value["costed"]), "风险数据不完整")
    return value
