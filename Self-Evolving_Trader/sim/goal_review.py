from __future__ import annotations

import io
import json
from datetime import date
from itertools import product

import numpy as np

from .entry_memory import ACTIONS
from .group_ledger import read
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table

LEVERS = (1, 2, 3, 5, 8)
RULES = ("固定名义金额比例", "全部复投", "保留利润", "一半复投")


def source(path, asof):
    if not (path / "proof.json").exists():
        return None
    cert = read(path / "proof.json")
    plan = json.loads(inspected(path.with_suffix(".json"), cert["plan"]))
    if plan["issued_ms"] > asof:
        return None
    return cert, plan["design"]


def summarize_levels(group, levers):
    require(group.shape[0] == len(levers) and group.shape[2] == 15, "账户矩阵不完整")
    status = group[:, :, 0]
    complete = status == 0
    require(np.isin(status, [0, 1, 2, 3]).all() and (group[:, :, 1][complete] == 30).all(), "窗口状态无效")
    common = np.all(complete, axis=0)
    rows = []
    for lev, mask, flags, v in zip(levers, complete, status, group, strict=True):
        names = ("settled", "liquidations", "missing", "open")
        counts = dict(zip(names, np.bincount(flags.astype(int), minlength=4).tolist(), strict=True))
        pair = v[common, 5]
        require(np.isfinite(v[mask, 5]).all(), "结清金额缺失")
        rows.append(
            dict(
                leverage=lev,
                **counts,
                active=int((mask & (v[:, 10] > 0)).sum()),
                days=int(v[mask, 2].max(initial=0)),
                longest=int(v[mask, 3].max(initial=0)),
                common=len(pair),
                median=float(np.median(pair)) if len(pair) else None,
                medianAll=float(np.median(v[mask, 5])) if mask.any() else None,
                profitable=int((pair > 0).sum()),
                worst=float(v[mask, 6].min()) if mask.any() else None,
                draw=float(v[mask, 8].max()) if mask.any() else None,
            )
        )
    return rows


def details(rows, removed, start, initial, goal):
    from .realized_days import streak

    days = []
    prior = initial
    for i, r in enumerate(sorted(rows, key=lambda v: int(v["日初"]))):
        stamp = int(r["日初"])
        require(stamp == start + i * 86400 and abs(number(r["期初"]) - prior) < 1e-6, "期初金额或日期不符")
        gross, fee, funding, net, closed = (
            number(r[f]) for f in ("毛额", "手续费", "资金费", "结算净额", "期末")
        )
        require(abs(gross - fee - funding - net) < 1e-6 and abs(closed - prior - net) < 1e-6, "逐日净额不符")
        days.append(
            {
                "start": stamp,
                "balance": closed,
                "net": net,
                "fee": fee,
                "funding": funding,
                "gross": gross,
                "reached": net >= goal,
                "scene": r["情形"],
                "entries": int(number(r["开仓"])),
                "exposure": number(r["最大敞口"]),
            }
        )
        prior = closed
    require(len(days) == 30, "示例缺少完整结算")
    valid = [r for r in removed if r["退出状态"] == "0" and int(r["可影响"])]
    require(valid and len({r["移除标的"] for r in removed}) == len(removed), "剔除记录有误")
    asset = max(valid, key=lambda r: number(r["保留贡献"]))
    require(
        abs(number(asset["移除后净额"]) + number(asset["保留贡献"]) - prior + initial) < 1e-6,
        "剔除模拟未核平",
    )
    reached = [r["reached"] for r in days]
    count, offset = streak(reached)
    return {
        "start": start,
        "net": prior - initial,
        "days": days,
        "achieved": sum(reached),
        "longest": int(count),
        "offset": int(offset),
        "excluded": asset["移除标的"],
        "remaining": number(asset["移除后净额"]),
        "otherDays": int(number(asset["移除后达标天数"])),
        "otherStreak": int(number(asset["移除后最长"])),
        "untested": len(removed) - sum(r["退出状态"] == "0" for r in removed),
    }


def examples(folder, meta, grid, index, positions, plan):
    start = (date.fromisoformat(plan["主日期"]) - date(1970, 1, 1)).days * 86400 - 28800

    def selected(file):
        return [
            r
            for r in table(folder, file, meta["files"])
            if int(r["起点"]) == start
            and int(r["策略"]) == 0
            and int(r["逐仓倍数"]) == 3
            and int(r["资金规则"]) == 3
            and not int(r["名单"])
            and number(r["止损比例"]) == 0.06
            and number(r["维护率"]) == 0.05
        ]

    ledger, assets = selected("ledger.csv"), selected("assets.csv")
    result = []
    for env in (0, 1):
        days = [r for r in ledger if int(r["环境"]) == env]
        names = [r for r in assets if int(r["环境"]) == env]
        values = details(days, names, start, plan["资金"], plan["日目标"])
        cfg = index[0, env, 3, 3, 0.05, 0.06]
        base = grid[cfg, positions[start, 0]]
        require(
            base[0] == 0
            and abs(values["net"] - base[5]) < 1e-6
            and values["achieved"] == base[2]
            and values["longest"] == base[3]
            and values["offset"] == base[4],
            "逐日账本与完整区间不一致",
        )
        result.append(dict(**values, env=env, draw=float(base[8])))
    return result


def target_panel(home, asof):
    rolling = home / "cash-rolling-171"
    example = home / "cash-drivers-172"
    main = source(rolling, asof)
    sample = source(example, asof)
    if not main or not sample:
        return None
    proof, design = main
    meta, plan = sample
    require(
        design["日净额"] == plan["日目标"] == 10
        and design["天数"] == plan["日数"] == 30
        and design["资金"] == plan["资金"] == 80,
        "任务目标已改变",
    )
    raw = inspected(rolling / "windows.npz", proof["files"]["windows.npz"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as records:
        jobs, starts, grid = (records[k] for k in ("jobs", "starts", "grid"))
    index = {tuple(k): i for i, k in enumerate(jobs)}
    positions = {tuple(k): i for i, k in enumerate(starts)}
    require(
        grid.shape == (proof["jobs"], proof["periods"], 15) == (len(index), len(positions), 15),
        "窗口或参数重复",
    )
    main_set = starts[:, 1] == 0
    require(
        np.array_equal(np.diff(starts[main_set, 0]), np.full(int(main_set.sum()) - 1, 86400)), "缺少连续起点"
    )
    passed = (grid[:, :, 0] == 0) & (grid[:, :, 1] == 30) & (grid[:, :, 2] == 30) & (grid[:, :, 3] == 30)
    require(np.array_equal(passed, grid[:, :, 14]) and int(passed.sum()) == proof["passed"], "达标数量异常")
    profiles = []
    for env, mode, margin, stop in product((0, 1), range(len(RULES)), (0.05, 0.10), (0.03, 0.06)):
        ids = [index[0, env, lev, mode, margin, stop] for lev in LEVERS]
        group = grid[ids][:, main_set, :]
        profiles.append(
            {
                "env": env,
                "mode": mode,
                "margin": margin,
                "stop": stop,
                "rows": summarize_levels(group, LEVERS),
            }
        )
    return {
        "capital": 80,
        "goal": 10,
        "length": 30,
        "paper": True,
        "windows": int(passed.size),
        "passed": proof["passed"],
        "starts": int(main_set.sum()),
        "liquidations": int((grid[:, :, 0] == 1).sum()),
        "longest": int(grid[:, :, 3][grid[:, :, 0] == 0].max()),
        "profiles": profiles,
        "rules": list(RULES),
        "examples": examples(example, meta, grid, index, positions, plan),
        "proof": digest(rolling / "proof.json"),
        "exampleProof": digest(example / "proof.json"),
    }


def shadow_breakdown(cases, asof):
    require(len({r["id"] for r in cases}) == len(cases), "同一观察被重复计入")
    require(
        all(
            r["known"] <= asof
            and r["start"] < r["end"] <= r["known"]
            and r["shadowOnly"] is True
            and number(r["accountCredit"]) == 0
            and set(r["paths"]) == set(ACTIONS)
            for r in cases
        ),
        "经验回放越界",
    )
    ready = [r for r in cases if r["complete"]]
    missed = [r for r in ready if not r["paths"][ACTIONS[0]]["filled"]]
    rows = []
    for action in ACTIONS:
        paths = [r["paths"][action] for r in missed]
        fills = [number(p["net"]) for p in paths if p["filled"]]
        require(all(t["filled"] or number(t["net"]) == 0 for t in paths), "未成交存在损益")
        rows.append(
            {
                "action": action,
                "filled": len(fills),
                "profitable": sum(n > 0 for n in fills),
                "negative": sum(n < 0 for n in fills),
                "net": sum(fills),
                "improved": sum(
                    number(r["paths"][action]["net"]) > number(r["paths"][ACTIONS[0]]["net"]) + 1e-9
                    for r in ready
                ),
            }
        )
    return {"plans": len(cases), "complete": len(ready), "missed": len(missed), "alternatives": rows}


def forward_review(home, asof):
    folder = home / "entry-followup-169"
    path = folder / "decision.json"
    if not path.exists():
        return None
    data = read(path)
    if data["issued"] > asof:
        return None
    spec = json.loads(inspected(folder.with_suffix(".json"), data["plan"]))["design"]
    require(data["issued"] < spec["执行"] * 1000 and spec["实盘"] is False, "建议记录不符合事前要求")
    proposals = data["proposals"]
    results = folder / "results.json"
    viewed = {}
    if results.exists() and asof >= (spec["主评价"] + 90) * 1000:
        result = read(results)
        require(
            result["decision"] == digest(path)
            and result["plan"] == data["plan"]
            and result["accountCredit"] == 0
            and result["quotes"] == digest(folder / "quotes.json"),
            "事后核验输入不符",
        )
        observed = result["observations"]
        if all(r["known"] <= asof for r in observed) and all(
            read(f)["received"] <= asof for f in (folder / "receipts").glob("*.json")
        ):
            shadow_breakdown(observed, asof)
            viewed = {r["symbol"]: r for r in observed}
            require(
                len(viewed) == len(observed) == len(proposals)
                and set(viewed) == {r["symbol"] for r in proposals},
                "经验样本数不符",
            )
    scenarios = []
    for v in proposals:
        require(v["observed"] <= data["issued"] and not v["applied"], "经验建议执行状态异常")
        case = viewed.get(v["symbol"])
        values = None
        if case and case["complete"]:
            values = [number(case["paths"][k]["net"]) for k in ACTIONS]
        scenarios.append(
            {
                "symbol": v["symbol"],
                "reason": v["reason"],
                "advice": v["advice"],
                "applied": False,
                "result": "已复核" if values is not None else "结果缺失" if case else "待复核",
                "values": values,
            }
        )
    return {"issued": data["issued"], "due": spec["主评价"], "proof": digest(path), "rows": scenarios}


def entries_panel(home, asof):
    folder = home / "entry-evidence-168"
    found = source(folder, asof)
    if not found:
        return None
    proof, _ = found

    def raw(name):
        return json.loads(inspected(folder / name, proof["files"][name]))

    cases = raw("cases.json")
    if any(r["known"] > asof for r in cases):
        return None
    decisions = raw("decisions.json")
    require(
        {d["id"] for d in decisions} == {r["id"] for r in cases} and len(decisions) == len(cases),
        "入场决策对应错误",
    )
    summary = shadow_breakdown(cases, asof)
    counts = proof["summary"]
    require(
        all(counts[k] == summary[k] for k in ("plans", "complete", "missed"))
        and counts["variants"] == len(ACTIONS) * len(cases)
        and counts["accountCredit"] == 0
        and counts["cards"] == len(raw("cards.json"))
        and counts["eligible"] == sum(d["advice"] is not None for d in decisions)
        and not any(d.get("applied") for d in decisions),
        "入场学习统计未核对",
    )
    return dict(
        **summary,
        eligible=counts["eligible"],
        cards=counts["cards"],
        credit=0,
        forward=forward_review(home, asof),
        proof=digest(folder / "proof.json"),
    )


def validate_panels(study):
    goal = study.get("target")
    if goal:
        require(
            goal["paper"] and goal["capital"] == 80 and goal["goal"] == 10 and goal["length"] == 30,
            "目标口径变化",
        )
        require(
            0 <= goal["passed"] <= goal["windows"]
            and 0 <= goal["longest"] <= 30
            and (goal["longest"] == 30) == bool(goal["passed"]),
            "窗口计数不符",
        )
        require(
            len({(v["env"], v["mode"], v["margin"], v["stop"]) for v in goal["profiles"]})
            == len(goal["profiles"])
            == 32,
            "杠杆分组重复或缺失",
        )
        for profile in goal["profiles"]:
            require(tuple(r["leverage"] for r in profile["rows"]) == LEVERS, "杠杆对照缺失")
            for row in profile["rows"]:
                require(
                    sum(row[k] for k in ("settled", "liquidations", "missing", "open")) == goal["starts"]
                    and 0 <= row["common"] <= row["settled"]
                    and 0 <= row["longest"] <= row["days"] <= 30,
                    "起点计数有误",
                )
        for example in goal["examples"]:
            days = example["days"]
            require(
                len(days) == 30
                and abs(sum(v["net"] for v in days) - example["net"]) < 1e-6
                and sum(v["net"] >= 10 for v in days) == example["achieved"],
                "示例汇总有误",
            )
    entries = study.get("entries")
    if entries:
        require(
            entries["credit"] == 0 and 0 <= entries["missed"] <= entries["complete"] <= entries["plans"],
            "候选经验计入收益",
        )
        require(
            tuple(v["action"] for v in entries["alternatives"]) == ACTIONS
            and all(
                v["profitable"] + v["negative"] <= v["filled"] <= entries["missed"]
                for v in entries["alternatives"]
            ),
            "经验计数不一致",
        )
