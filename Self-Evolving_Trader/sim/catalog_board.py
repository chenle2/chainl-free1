from __future__ import annotations

import json

from .candidate_archive import REGISTRY, STUDIES, digest
from .candidate_archive import validate as verify
from .feedback import require
from .group_ledger import read


def compact(source):
    verify(source)
    items = []
    for row in source["收益候选"]:
        config = row["参数"]
        tests = row["重启复验"]
        values = []
        for env in ("四年常规", "四年压力", "后段常规", "后段压力"):
            r = row[env]
            values.append(
                [
                    round(r["净额"], 4),
                    round(r["净差"], 4),
                    round(r["最大回撤"], 3),
                    round(r["最差净值日"], 4),
                    round(r["最差百分之五"], 4),
                    int(r["双达标"]),
                    int(r["连续"]),
                ]
            )
        items.append(
            {
                "id": row["编号"],
                "setup": [
                    int(config["家族"]),
                    config["复投"],
                    config["补充比例"],
                    config["止盈"],
                    config["止损"],
                    config["日损率"],
                ],
                "why": row["保留原因"],
                "next": row["复验方向"],
                "results": values,
                "risk": row["风险通过组数"],
                "robust": row["扩展风险通过组数"],
                "restarts": [
                    tests["增收"],
                    tests["可比"],
                    tests["未结清"],
                    tests["最弱起点"],
                    tests["执行"],
                    round(tests["最小净差"], 3),
                ],
                "fresh": [round(r["净额"], 4) for r in row["跨年三日"]],
                "changed": any(r["成交变化"] for r in row["跨年三日"]),
                "longest": row["最长连续"],
            }
        )
    (special,) = source["专项候选"]
    metrics = source["入选过程"]
    return {
        "paper": True,
        "adopted": False,
        "study": 249,
        "pool": metrics["原始配置"],
        "prior": metrics["前段初筛"],
        "count": metrics["核心增收"],
        "passed": metrics["核心风险均未增加"],
        "cases": items,
        "exception": {
            "study": special["研究轮次"],
            "when": special["风险时间"],
            "n": special["相关路径"],
            "events": special["独立事件"],
            "why": special["保留原因"],
            "limit": special["局限"],
            "next": special["复验方向"],
        },
    }


def snapshot(project, home, asof):
    path = project / REGISTRY
    latest = home / STUDIES[-1] / "proof.json"
    if (
        not path.is_file()
        or not latest.is_file()
        or max(latest.stat().st_mtime_ns, path.stat().st_mtime_ns) // 1000000 > asof
    ):
        return None
    source = read(path)
    for name in STUDIES:
        expected = source["证据"][name]
        require(
            expected["计划"] == digest(home / (name + ".json"))
            and expected["凭据"] == digest(home / name / "proof.json"),
            "策略留档凭据不匹配",
        )
    result = compact(source)
    result["sha"] = digest(path)
    require(
        len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()) < 57000,
        "候选摘要超过面板容量",
    )
    return result


def validate(data):
    if data is None:
        return
    require(
        data["paper"] is True and data["adopted"] is False and data["study"] == 249, "研究候选使用范围错误"
    )
    rows = data["cases"]
    require(
        len(rows) == data["count"] == len({r["id"] for r in rows})
        and sum(r["risk"] == 4 for r in rows) == data["passed"],
        "留存计数异常",
    )
    require(0 < data["passed"] <= data["count"] <= data["prior"] <= data["pool"], "筛选数量不符")
    for r in rows:
        require(
            0 <= r["risk"] <= 4 and r["risk"] <= r["robust"] <= 16 and r["why"] and r["next"], "留存依据不全"
        )
        ok, paired, failed, *_ = r["restarts"]
        require(0 <= ok <= paired and paired + failed == 70 and r["longest"] < 30, "重启或连续目标错误")
        require(
            len(r["results"]) == 4
            and all(v[1] > 0 and len(v) == 7 and v[-1] <= r["longest"] for v in r["results"]),
            "收益样本有误",
        )
    item = data["exception"]
    require(item["events"] == 1 and item["n"] >= 1 and item["why"] and item["limit"], "反例重复计算")
