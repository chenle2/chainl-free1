from __future__ import annotations

import csv
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pressure_audit import HOME

from sim.feedback import require, stable_sum
from sim.group_ledger import frozen, read
from sim.paired_positions import paired
from sim.rate_audit import write_csv
from sim.regime_observation import digest

ROOT = HOME / "switch-stability-151"
OUT = Path("evaluations/live/continuation/paired-151")
ACTIONS = ("维持原版", "仅暂停新仓", "处理跨时段持仓", "提前三小时暂停")
EXIT = {1: "目标退出", 2: "单笔止损", 3: "止盈", 4: "账户日损", 5: "月末退出"}


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def condition(row):
    return float(row["规模"]), int(row["入场"]), int(row["高费"]), int(row["退出"]), int(row["名单"])


def cause(net, gross, fee, funding, action):
    if net >= 0:
        return "净额非负"
    if net + fee >= 0:
        return "手续费改变盈亏方向"
    if net + funding >= 0:
        return "资金费改变盈亏方向"
    if gross >= 0:
        return "合计成本改变盈亏方向"
    if action == 2:
        return "价格不利触及保护"
    if action == 4:
        return "组合风险触发退出"
    return "持有期净价格变化不利"


def analyze(scenario, rows, choices, assets):
    blocks = paired(rows)
    periods = defaultdict(list)
    for event in blocks:
        periods[event[0], event[1]].append(event)
    clocks = {k: [v[2] for v in values] for k, values in periods.items()}
    legs = []
    for row in rows:
        name, t = row["币种"], int(row["开仓"])
        date = datetime.fromtimestamp(t, timezone.utc)
        month = (date.year - 2023) * 12 + date.month
        branch = choices[scenario[0], scenario[-1], month]
        for arm in ("原", "新"):
            signed = float(row[arm + "数量"])
            if not signed:
                continue
            side = 1 if signed > 0 else -1
            j = bisect_right(clocks[name, side], t) - 1
            v = periods[name, side][j]
            close = int(row[arm + "离场"])
            require(v[2] <= t <= close <= v[3], "持仓分组与区间不匹配")
            gross, fee, funding, net = [float(row[arm + k]) for k in ("毛收益", "手续费", "资金费", "净额")]
            action = int(row[arm + "类型"])
            group = branch if arm == "新" else 0
            legs.append(
                [
                    *scenario,
                    arm,
                    name,
                    month,
                    t,
                    close,
                    (close - t) / 3600,
                    signed,
                    float(row[arm + "入价"]),
                    EXIT[action],
                    ACTIONS[group],
                    v[2],
                    v[4],
                    cause(net, gross, fee, funding, action),
                    gross,
                    fee,
                    funding,
                    net,
                ]
            )
    reference = assets[scenario, 0]
    selected = assets[scenario, 3]
    for arm, proof in (("原", reference), ("新", selected)):
        items = [r for r in legs if r[5] == arm]
        require(len(items) == int(float(proof["开仓"])), "开仓数量差异")
        for index, field in ((-1, "净收益"), (-2, "资金费"), (-3, "手续费")):
            require(abs(stable_sum(v[index] for v in items) - float(proof[field])) < 1e-6, "账户分项未核平")
    require(abs(stable_sum(v[-1] for v in blocks) - float(selected["增量"])) < 1e-6, "增量不一致")
    return legs, [[*scenario, *v] for v in blocks]


def summary(legs, windows):
    labels = defaultdict(list)
    changes = defaultdict(list)
    for r in legs:
        if r[:5] != [1, 15, 0, 1, 0]:
            continue
        labels[r[5]].append(r)
    for r in windows:
        if r[:5] == [1, 15, 0, 1, 0]:
            changes[r[9]].append(r[-1])
    result = {}
    for arm, items in labels.items():
        net = [r[-1] for r in items]
        names = Counter()
        for r in items:
            names[r[6]] += r[-1]
        result[arm] = {
            "开仓": len(net),
            "盈利": sum(v > 0 for v in net),
            "亏损": sum(v < 0 for v in net),
            "净额": stable_sum(net),
            "净时均": stable_sum(net) / 34896,
            "最大单次亏损": min(net),
            "手续费": stable_sum(v[-3] for v in items),
            "资金费": stable_sum(v[-2] for v in items),
            "亏损分类": dict(Counter(v[-5] for v in items if v[-1] < 0)),
            "最差标的": [list(v) for v in sorted(names.items(), key=lambda v: v[1])[:5]],
            "最优标的": [list(v) for v in names.most_common(5)],
        }
    result["行为"] = {
        k: {
            "区间": len(v),
            "净增量": stable_sum(v),
            "避免损失或多赚": stable_sum(x for x in v if x > 0),
            "错过收益或多亏": stable_sum(-x for x in v if x < 0),
        }
        for k, v in changes.items()
    }
    return result


def main():
    proof = read(ROOT / "proof.json")
    repeat = read(ROOT / "recheck/proof.json")
    require(proof["files"] == repeat["files"] and proof["risk"] == repeat["risk"], "复验变化")
    require(all(digest(ROOT / f) == h for f, h in (proof["files"] | proof["risk"]).items()), "原始文件变化")
    policies = {
        (float(r["规模"]), int(r["名单"]), int(r["月序"])): int(r["采用"])
        for r in records(ROOT / "choices.csv")
        if r["方案"] == "3"
    }
    accounts = {
        (condition(v), int(v["规则"])): v for v in records(ROOT / "profiles.csv") if v["规则"] in ("0", "3")
    }
    groups = defaultdict(list)
    for r in records(ROOT / "positions.csv"):
        for branch in (0, 1):
            if r["年"] == "2026" and int(r["名单"]) != branch:
                continue
            groups[(*condition(r)[:-1], branch)].append(r)
    legs = []
    paths = []
    for k, v in sorted(groups.items()):
        details, events = analyze(k, v, policies, accounts)
        legs.extend(details)
        paths.extend(events)
    require(set(groups) == {k for k, tag in accounts if tag == 3} and len(groups) == 80, "压力环境未覆盖")
    OUT.mkdir(parents=True, exist_ok=True)
    key = "规模 入场 高费 退出 名单 "
    fields = "组别 币种 月序 开仓 平仓 持有小时 有符号数量 价格 平仓条件 入场政策 区间起点 路径变化 归因 毛收益 手续费 资金费 净收益"
    effect = "币种 方向 区间起点 区间终点 变化 原笔数 新笔数 原净额 新净额 毛额差 手续费差 资金费差 贡献"
    files = {}
    for name, header, rows in [("legs.csv", fields, legs), ("effects.csv", effect, paths)]:
        columns = (key + header).split()
        require(all(len(v) == len(columns) for v in rows), "归因字段错误")
        write_csv(OUT / name, columns, rows)
        files[name] = digest(OUT / name)
    result = summary(legs, paths)
    frozen(
        OUT / "proof.json",
        {
            "source": digest(ROOT / "proof.json"),
            "code": digest(Path(__file__)),
            "files": files,
            "situations": len(groups),
            "legs": len(legs),
            "paths": len(paths),
            "standard": result,
        },
    )
    print("闭合持仓复核", len(legs), len(paths), result["新"]["净额"])


if __name__ == "__main__":
    main()
