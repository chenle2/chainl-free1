from __future__ import annotations

import io
import json

import numpy as np

from .account_replay_board import registered
from .group_ledger import read
from .holding_compare import compare
from .regime_observation import digest
from .study_snapshot import inspected, number, require


def holding_periods(root, home, asof):
    window = home / "forward-duration-165"
    original = root / "live/forward-top-161"
    if not (window / "proof.json").is_file():
        return None
    proof = read(window / "proof.json")
    plan = json.loads(inspected(window.with_suffix(".json"), proof["plan"]))
    if plan["issued_ms"] > asof:
        return None
    saved = proof["files"]
    sources = {k: json.loads(inspected(window / k, h)) for k, h in saved.items()}
    grades = [json.loads(inspected(original / "grade-60/result.json", proof["primary"]))]
    opening = json.loads(inspected(original / "books-0.json", proof["initial"]))
    for m in (180, 360):
        result = sources[f"grade-{m}/result.json"]
        require(
            result["plan"] == proof["plan"]
            and result["primary"] == proof["primary"]
            and result["initial"] == proof["initial"]
            and all(saved[k] == v for k, v in result["sources"].items()),
            "延长持有时原始成交变化",
        )
        if sources[f"books-{m}.json"]["saved"] > asof or any(
            sources[k]["received"] > asof for k in result["sources"] if "/receipts/" in k
        ):
            return None
        grades.append(result)
    actual = compare(
        opening["accounts"],
        grades,
        opening["start"],
        plan["design"]["窗口"],
        plan["design"]["采集秒数"] * 1000,
    )
    require(sources["comparison.json"] == actual and actual["paper"], "持仓对照无法还原")
    return {
        "start": actual["start"],
        "end": actual["end"],
        "hours": actual["hours"],
        "rows": [
            {
                "name": r["account"],
                "net": r["net"],
                "change": r["change"],
                "repeat": r["sameAs"],
                "complete": r["complete"],
            }
            for r in actual["rows"]
        ],
        "proof": digest(window / "proof.json"),
    }


def same_weights(assignment, archive):
    with np.load(io.BytesIO(archive), allow_pickle=False) as arrays:
        stable = arrays["persistent"]
        expand = arrays["expansion"]
        clock = arrays["clock"]
        require(
            stable.shape == expand.shape == (len(clock), 20)
            and len(clock) == assignment["hours"]
            and clock[-1] == assignment["t"]
            and np.all(np.diff(clock) == 3600),
            "信号时点或宽度变化",
        )
        require(np.isfinite(stable).all() and np.isfinite(expand).all(), "预测权重无效")
        np.testing.assert_array_equal(stable[-1], assignment["weights"]["36"])
        np.testing.assert_array_equal(expand[-1], assignment["weights"]["56"])
        diff = np.max(abs(stable - expand), axis=1) > 1e-8
        require(int(diff.sum()) == assignment["changed"], "目标差异数量不符")
        return bool(diff[-1])


def model_result(row, report, folder):
    require(
        report["paper"]
        and report["start"] == row["start"]
        and report["orders"] == digest(folder / "orders.json"),
        "复核与定价未对齐",
    )
    require(all(digest(folder / k) == h for k, h in report["files"].items()), "双模型盘口凭据异常")
    if not report["ready"]:
        row["state"] = "缺少共同报价"
        return
    require(
        report["start"] * 1000 <= report["entry"] < (report["start"] + 90) * 1000
        and (report["start"] + 3600) * 1000 <= report["finish"] < (report["start"] + 3690) * 1000,
        "开平仓不在登记时段",
    )
    require(report["finish"] <= report["known"], "结算尚未完成")
    versions = [v for v in report["accounts"] if v["mm"] == 0.05]
    require(len(versions) == 1, "缺少同一维持率条件")
    values = versions[0]
    old, new = (values["accounts"][k] for k in ("56", "36"))
    require(values["changed"] == (old["execution"] != new["execution"]), "持仓变动状态有误")
    row.update(changed=values["changed"], state="未结清")
    if not values["valid"]:
        return
    before, after = number(old["value"]["net"]), number(new["value"]["net"])
    row.update(state="已结清", before=before, after=after, increment=number(values["increment"]))


def family_event(root, t, plan, asof):
    folder = root / "live/fresh-families-211" / str(t)
    main = root / "live/forward-margin-183" / str(t)
    start = t + 900
    row = {
        "start": start,
        "state": "待准备" if asof < t * 1000 else "无事前记录",
        "known": None,
        "hours": None,
        "different": None,
        "shares": None,
        "changed": None,
        "ordersAt": None,
        "before": None,
        "after": None,
        "increment": None,
    }
    if not (folder / "forecast.json").exists():
        return row
    value = read(folder / "forecast.json")
    if value["known"] > asof:
        return row
    require(
        value["t"] == t
        and value["paper"]
        and not value["researchOnly"]
        and value["plan"] == plan
        and value["source"] == digest(main / "history.json"),
        "预先权重来源不匹配",
    )
    require(read(main / "history.json")["issued"] <= value["known"] < t * 1000, "整点前未登记")
    different = same_weights(value, inspected(folder / "observations.npz", value["series"]))
    row.update(
        state="已登记" if asof < start * 1000 else "无事前定价",
        hours=value["hours"],
        different=value["changed"],
        shares=different,
        known=value["known"],
    )
    if not (folder / "orders.json").exists():
        return row
    book = read(folder / "orders.json")
    if book["time"] > asof:
        return row
    require(
        book["paper"]
        and book["plan"] == plan
        and book["start"] == start
        and book["forecast"] == digest(folder / "forecast.json")
        and book["reference"] == digest(main / "orders.json")
        and (start - 60) * 1000 <= book["time"] < start * 1000,
        "双模型定价未核对",
    )
    row.update(
        ordersAt=book["time"],
        state="等待入场" if asof < start * 1000 else "观察中" if asof < (start + 3600) * 1000 else "待复核",
    )
    if not (folder / "report.json").exists():
        return row
    report = read(folder / "report.json")
    if report["known"] <= asof:
        require(report["plan"] == plan, "复核方案不同")
        model_result(row, report, folder)
    return row


def snapshot(root, home, asof):
    plan = registered(home, "fresh-families-211", asof)
    if not plan:
        return None
    key = digest(home / "fresh-families-211.json")
    require(not plan["design"]["实盘"] and plan["design"]["基础家族"] == [56, 36], "双模型研究范围有误")
    slots = plan["design"]["时点"]
    return {
        "paper": True,
        "study": 211,
        "plan": key,
        "events": [family_event(root, t, key, asof) for t in slots],
        "duration": holding_periods(root, home, asof),
    }


def validate(value):
    if value is None:
        return
    require(
        value["paper"]
        and value["study"] == 211
        and len(value["events"]) == len({x["start"] for x in value["events"]}) == 5,
        "双模型时点重复或缺漏",
    )
    for row in value["events"]:
        start = row["start"] * 1000
        if row["known"] is not None:
            require(
                row["known"] < start - 900000 and 0 <= row["different"] <= row["hours"], "目标权重时点无效"
            )
        if row["ordersAt"] is not None:
            require(row["known"] is not None and start - 60000 <= row["ordersAt"] < start, "事前定价资料不全")
        if row["state"] == "已结清":
            require(
                row["ordersAt"] is not None
                and abs(number(row["after"]) - number(row["before"]) - number(row["increment"])) < 1e-7
                and (row["changed"] or abs(row["increment"]) < 1e-7),
                "同一成交错误计入贡献",
            )
        else:
            require(row["before"] is row["after"] is row["increment"] is None, "未结清却计入损益")
    sample = value.get("duration")
    if not sample:
        return
    require(
        sample["hours"] is not None
        and abs(sample["hours"] * 3600000 + sample["start"] * 1000 - sample["end"]) < 1
        and len(sample["rows"]) == 4,
        "退出对照期限变化",
    )
    versions = {r["name"]: r for r in sample["rows"]}
    require(len(versions) == 4, "退出方案重复")
    for row in sample["rows"]:
        if row["repeat"] is not None:
            require(versions[row["repeat"]]["net"] == row["net"], "相同持仓重复收益不同")
        require(len(row["net"]) == len(row["change"]) == 3, "期限不完整")
        if row["complete"]:
            require(
                all(
                    abs(number(x) - number(row["net"][0]) - number(y)) < 1e-7
                    for x, y in zip(row["net"], row["change"], strict=True)
                ),
                "跨期收益变化不符",
            )
