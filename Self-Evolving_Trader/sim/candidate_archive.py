from __future__ import annotations

import argparse
import csv
import math
from hashlib import sha256
from pathlib import Path

from .feedback import require
from .group_ledger import frozen, read

BASE = Path("evaluations/settled/factor-study/iteration/minute-fills/pressure-gain")
REGISTRY = Path("knowledge/strategies/retained-249.json")
STUDIES = (
    "adaptive-election-241",
    "signal-refresh-242",
    "risk-bounded-exits-245",
    "risk-stability-248",
    "candidate-recheck-249",
)
RISK = ("回撤差", "最差日损差", "尾部差", "穿透差", "日内浮亏差", "低点差", "余量差")
PARAMS = ("家族", "复核", "复投", "补充比例", "止盈", "止损", "日损率")
REASONS = {
    3006: "补充日使用半额仓位。在通过核心七项风险对照的三个候选中，四年常规和压力净额最高。",
    3060: "与3006号仅相差补充日额度。保留四分之三仓位作为中间对照，区分仓位和择时贡献。",
    3114: "与3006、3060号使用相同信号和复投条件，保留完整补充额度，检验增大仓位是否只放大尾部亏损。",
    2160: "半额补充下四年两个成本环境均增收。保留为延长止盈的收益对照，进一步检查压力环境单日损失加深的原因。",
    3564: "保留高净收益和极端损失同时增加的反例，用于检验提高止盈门槛后收益是否过度集中。",
    3582: "四年常规和压力回放的最长连续达标日均与原版持平，保留以研究净额提升和持续性之间的关系。",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(folder, name):
    path = folder / name
    require(digest(path) == read(folder / "proof.json")["files"][name], "候选证据摘要变化")
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def amount(v):
    x = float(v)
    require(math.isfinite(x), "候选指标无效")
    return round(x, 8)


def record(r):
    require(int(r["状态"]) == 0 and int(r["天数"]) == int(r["结清"]), "未结清账户不能作收益依据")
    cash = amount(r["净额"])
    require(
        abs(cash - (amount(r["已结余额"]) - 80)) < 1e-6
        and abs(cash / (int(r["天数"]) * 24) - amount(r["每小时"])) < 1e-7,
        "资金或净时薪口径错误",
    )
    return {
        k: amount(r[k])
        for k in (
            "净额",
            "每小时",
            "净差",
            "最大回撤",
            "最差净值日",
            "最差百分之五",
            "最大超日损",
            "最深日损",
            "低点余额",
            "最低余量",
            "双达标",
            "连续",
        )
    }


def make_entry(index, check, whole, monthly, fresh):
    core = sorted(
        [r for r in whole if r["名单"] == r["剔除"] == "0"], key=lambda r: (int(r["环境"]), int(r["起点"]))
    )
    require(
        len(whole) == 16 and len(core) == 4 and len({(r["环境"], r["起始月"]) for r in core}) == 4,
        "情境对照有误",
    )
    require(all(int(r["状态"]) == 0 and amount(r["净差"]) > 1e-7 for r in core), "核心增量不合格")
    variants = {tuple(amount(r[k]) for k in PARAMS) for r in whole}
    require(len(variants) == 1 and len(monthly) == 70, "候选参数或启动对照缺失")
    setting = dict(zip(PARAMS, variants.pop(), strict=True))
    passed = sum(int(r["全部改善"]) for r in core)
    extra = sum(int(r["全部改善"]) for r in whole)
    require(passed == int(check["七项通过"]) and extra == int(check["扩展七项"]), "风险复验有差异")
    positions = [r for r in monthly if r["状态"] == "0"]
    missing = len(monthly) - len(positions)
    worst = min(positions, key=lambda r: float(r["净差"]))
    neg = amount(worst["净差"])
    lower = round(min(float(r["净差"]) for r in core), 4)
    reason = f"四组核心回放均增收，最少增加{lower:.4f} USDT。"
    reason += REASONS.get(
        index, f"保留为{setting['止盈']:g} USDT止盈、{setting['复投']:.1%}复投的对照，检验月初重启后的差异。"
    )
    weaknesses = [k for k in RISK if any(float(r[k]) > 1e-7 for r in core)]
    failures = [r for r in monthly if r["状态"] != "0"]
    fresh = sorted(fresh, key=lambda x: int(x["环境"]))
    require(
        len(fresh) == 2 and all(r["状态"] == "0" and r["完整方案"] == "1" for r in fresh), "跨年对照有缺口"
    )
    require(all(int(r["成交变化"]) or abs(float(r["净差"])) < 1e-6 for r in fresh), "重复成交计入增量")
    return {
        "编号": index,
        "研究轮次": 245,
        "保留类别": "收益筛选",
        "保留原因": reason,
        "参数": setting,
        "收益筛选": "四组均增收",
        "风险通过组数": passed,
        "扩展风险通过组数": extra,
        "核心风险恶化项": weaknesses,
        "四年常规": record(core[0]),
        "后段常规": record(core[1]),
        "四年压力": record(core[2]),
        "后段压力": record(core[3]),
        "重启复验": {
            "总数": len(monthly),
            "可比": len(positions),
            "增收": sum(float(r["净差"]) > 1e-7 for r in positions),
            "未结清": missing,
            "未结清起点": [[v["起始月"], int(v["环境"]), int(v["失败时刻"])] for v in failures],
            "最弱起点": worst["起始月"],
            "执行": int(worst["环境"]),
            "最小净差": neg,
        },
        "跨年三日": [
            {
                "环境": int(r["环境"]),
                "净额": amount(r["净额"]),
                "净差": amount(r["净差"]),
                "成交变化": bool(int(r["成交变化"])),
            }
            for r in fresh
        ],
        "最长连续": max(int(r["连续"]) for r in positions + core),
        "复验方向": "先复核未结清原因及可成交量。"
        if missing
        else "在新月份验证补充交易是否真实改善持仓和尾部风险。"
        if passed == 4
        else "固定原信号，分别检验降仓、提前退出及复投的风险增量。",
        "连续盈利达标": False,
        "允许采用": False,
        "实盘": False,
    }


def stress_case(rows):
    source = [r for r in rows if r["方案"] == "0" and r["环境"] == "1" and r["规则"] in ("0", "1")]
    previous = {
        (r["名单"], r["剔除"], r["起始月"]): r for r in source if r["规则"] == "0" and r["状态"] == "1"
    }
    after = {(r["名单"], r["剔除"], r["起始月"]): r for r in source if r["规则"] == "1"}
    stamps = {int(r["失败时刻"]) for r in previous.values()}
    require(len(stamps) == 1 and all(after[k]["状态"] == "0" for k in previous), "风险事件无法对应")
    return {
        "研究轮次": 242,
        "方案": 0,
        "规则": 1,
        "保留类别": "风险识别",
        "收益筛选": "未通过",
        "风险时间": stamps.pop(),
        "相关路径": len(previous),
        "独立事件": 1,
        "保留原因": "同一市场急跌导致多条路径强平。入场前再次检查个币与市场同步变化，避开了该次失效开仓。保留以研究信号在等待成交期间失效的问题。",
        "局限": "触发集中在一次已知事件，压力条件下全程收益仍低于36-52。",
        "复验方向": "在后续独立急跌和急涨中同时统计减损和错失利润。提前信息失效或风险上升时停用。",
        "连续盈利达标": False,
        "允许采用": False,
        "实盘": False,
    }


def build(home):
    refs = {}
    for name in STUDIES:
        plan = home / (name + ".json")
        receipt = home / name / "proof.json"
        data = read(receipt)
        require(data["plan"] == digest(plan), "登记版本变化")
        refs[name] = {"计划": data["plan"], "凭据": digest(receipt), "程序": data["script"]}
    check, trial = home / STUDIES[3], home / STUDIES[4]
    flags = table(check, "checks.csv")
    selected = {int(v["编号"]): v for v in flags if int(v["核心增收"]) == 4}
    grid = table(check, "results.csv")
    positions = table(trial, "accounts.csv")
    new = table(trial, "new.csv")
    specs = read(trial.with_suffix(".json"))["design"]
    require(
        len(selected) == specs["候选数量"]
        and read(trial / "proof.json")["passed"] == read(trial / "proof.json")["full"] == 0,
        "候选数量或验收结果更新，须建立新版本",
    )
    entries = []
    for i, v in sorted(selected.items()):
        whole = [r for r in grid if int(r["编号"]) == i]
        monthly = [r for r in positions if int(r["编号"]) == i and r["起始月"] != "全程"]
        recent = [r for r in new if int(r["编号"]) == i and r["跨度"] == "3"]
        entries.append(make_entry(i, v, whole, monthly, recent))
    capture = {
        "版本": 249,
        "仅研究": True,
        "实盘": False,
        "策略采用": False,
        "证据": refs,
        "入选过程": {
            "原始配置": read(home / STUDIES[2] / "proof.json")["candidates"],
            "前段初筛": len(flags),
            "核心增收": len(entries),
            "核心风险均未增加": sum(r["风险通过组数"] == 4 for r in entries),
        },
        "口径": "初始80 USDT，逐仓2倍，参与资金名义上限1.2倍。已扣交易费、滑点、价差和资金费，每小时计入空仓。按北京时间逐日结清，现金与可平仓净值各增加10 USDT才计达标。",
        "范围": "四年从2023-01-02至2026-12-24，后段从2026-01-01独立重启。各自比较常规与压力两种执行。扩展含替换名单与剔除PIPPIN共16组。70组重启为35个月初及两种执行，同一日期可重复，限研究。跨年三日为2026-12-30至2027-01-01。",
        "基准": "原始36-52，压力暂停，参与已结利润25%，浮盈隔夜，10.1 USDT止盈。权益回撤、最差日、最差5%日均、日损穿透、日内最大浮亏、余额最低点和逐仓余量分别与同组基准比较。",
        "否证": "新时段未产生行为变化时贡献为零。样本外增量消失、费用上升后逆转或风险扩大时，保留反例并降低复验优先级。未通过风险及连续盈利要求不得进入采用环节。",
        "收益候选": entries,
        "专项候选": [stress_case(table(home / STUDIES[1], "accounts.csv"))],
    }
    validate(capture)
    return capture


def validate(data):
    require(
        data["版本"] == 249 and data["仅研究"] and not data["实盘"] and not data["策略采用"], "研究范围错误"
    )
    items = data["收益候选"]
    require(
        len({d["编号"] for d in items}) == len(items) == data["入选过程"]["核心增收"], "候选编号或数量重复"
    )
    for row in items + data["专项候选"]:
        require(
            row["保留原因"].strip()
            and row["复验方向"].strip()
            and not any(row[k] for k in ("连续盈利达标", "允许采用", "实盘")),
            "候选保留理由或授权错误",
        )
    for row in items:
        require(
            0 <= row["风险通过组数"] <= 4
            and 0 <= row["扩展风险通过组数"] <= 16
            and 0 <= row["最长连续"] < 30,
            "留档风险标记错误",
        )
        require(
            all(row[k]["净差"] > 0 for k in ("四年常规", "四年压力", "后段常规", "后段压力")),
            "未通过收益筛选",
        )
        require(row["重启复验"]["可比"] + row["重启复验"]["未结清"] == 70, "重启数不匹配")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("save", "verify"))
    task = parser.parse_args()
    values = build(BASE)
    if task.action == "save":
        REGISTRY.parent.mkdir(exist_ok=True, parents=True)
        frozen(REGISTRY, values)
    require(read(REGISTRY) == values, "保留记录已发生变化")
    print(values["入选过程"], len(values["专项候选"]))


if __name__ == "__main__":
    main()
