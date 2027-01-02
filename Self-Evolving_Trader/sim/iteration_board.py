from __future__ import annotations

import json
from statistics import median

from . import capital_board, carry_board, catalog_board, observation_board, recent_board
from .account_replay_board import cash_comparison, forward_panel, validate_replays
from .goal_review import entries_panel, target_panel, validate_panels
from .group_ledger import read
from .quote_diagnostics import diagnostics
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table


def compare_windows(rows, decisions, sizes):
    results = []
    for size in sizes:
        subset = [r for r in rows if number(r["规模"]) == size]
        primary = [r for r in subset if int(r["入场"]) == 15 and not int(r["高费"]) and not int(r["名单"])]
        starts = [r for r in primary if int(r["月数"]) == 12]
        main = [r for r in primary if int(r["月数"]) == 48]
        require(len(main) == 1 and len(starts) == 36, "主要评估区间不完整")
        require(len({(v["开始年"], v["开始月"]) for v in starts}) == 36, "启动时点重复")
        data = main[0]
        stress = [r for r in subset if int(r["月数"]) == 48]
        require(
            len(stress) == 16 and len({(r["入场"], r["高费"], r["名单"]) for r in stress}) == 16, "压力组不齐"
        )
        summary = [
            r for r in decisions if number(r["规模"]) == size and int(r["入场"]) == 15 and not int(r["高费"])
        ]
        require(len(summary) == 1, "启动评估缺失")
        require(all(int(r["小时"]) == 34896 for r in stress), "四年小时数变化")
        for r in subset:
            amount = number(r["新净收益"]) - number(r["原净收益"])
            require(abs(amount - number(r["增量"])) < 1e-6, "配对增量不符")
            require(abs(amount - number(r["每小时增量"]) * number(r["小时"])) < 1e-6, "增量低于核算精度")
        gains = [number(r["增量"]) for r in starts]
        positive = sum(v > 1e-7 for v in gains)
        require(
            positive == int(summary[0]["改善起点"])
            and abs(median(gains) - number(summary[0]["中位数"])) < 1e-7,
            "滚动起点核算不符",
        )
        results.append(
            {
                "size": size,
                "original": number(data["原净收益"]),
                "net": number(data["新净收益"]),
                "beforeRate": number(data["原每小时"]),
                "rate": number(data["新每小时"]),
                "beforeDraw": number(data["原回撤"]),
                "draw": number(data["新回撤"]),
                "day": number(data["新日损"]),
                "increment": number(data["增量"]),
                "minimum": min(number(v["增量"]) for v in stress),
                "stressWins": sum(number(v["增量"]) > 1e-7 for v in stress),
                "startWins": positive,
                "median": median(gains),
                "worstStart": min(gains),
            }
        )
    return results


def monthly(root, asof, sizes):
    path = root / "switch-stability-151"
    correction = root / "joint-feedback-150"
    if not (path / "recheck/proof.json").is_file() or not (correction / "proof.json").is_file():
        return None
    proof = read(path / "proof.json")
    copy = read(path / "recheck/proof.json")
    require(all(proof[k] == copy[k] for k in ("plan", "files", "risk")), "独立复算结果不一致")
    plan = json.loads(inspected(path.with_suffix(".json"), proof["plan"]))
    if asof < plan["issued_ms"]:
        return None
    selected = plan["design"]["方案"].index([5, 90, 1])
    rows = table(path, "profiles.csv", proof["files"])
    starts = table(path, "rolling.csv", proof["risk"])
    report = read(correction / "proof.json")
    expanded = root / "expanded-audit-158"
    if (expanded / "proof.json").is_file():
        latest = read(expanded / "proof.json")
        design = json.loads(inspected(expanded.with_suffix(".json"), latest["plan"]))
        if design["issued_ms"] <= asof:
            require(latest["tested"] >= report["tested"], "联合对照范围缩小")
            correction, report = expanded, latest
    inspected(correction / "bounds.csv", report["files"]["bounds.csv"])
    profiles = []
    for size in sizes:
        main = [r for r in rows if number(r["规模"]) == size and int(r["规则"]) == selected]
        require(
            len(main) == 16 and len({(r["入场"], r["高费"], r["名单"]) for r in main}) == 16,
            "月度选择对照不完整",
        )
        require(
            all(
                int(r["小时"]) == 34896 and abs(number(r["每小时增量"]) * 34896 - number(r["增量"])) < 1e-6
                for r in main
            ),
            "滚动方案时长或收益不一致",
        )
        standard = [r for r in main if int(r["入场"]) == 15 and not int(r["高费"]) and not int(r["名单"])]
        require(len(standard) == 1, "月度主项重复")
        s = standard[0]
        net, delta = number(s["净收益"]), number(s["增量"])
        rolling = [
            r
            for r in starts
            if number(r["规模"]) == size
            and int(r["入场"]) == 15
            and not int(r["高费"])
            and not int(r["名单"])
        ]
        require(
            len(rolling) == 36 and len({(r["开始年"], r["开始月"]) for r in rolling}) == 36, "滚动窗口不完整"
        )
        require(
            all(abs(number(r["新收益"]) - number(r["原收益"]) - number(r["增量"])) < 1e-6 for r in rolling),
            "起点收益未核平",
        )
        gains = [number(r["增量"]) for r in rolling]
        profiles.append(
            {
                "size": size,
                "original": net - delta,
                "net": net,
                "rate": number(s["每小时"]),
                "beforeRate": number(s["每小时"]) - number(s["每小时增量"]),
                "increment": delta,
                "draw": number(s["回撤"]),
                "beforeDraw": number(s["回撤"]) - number(s["回撤增量"]),
                "day": number(s["日损"]),
                "minimum": min(number(r["增量"]) for r in main),
                "stressWins": sum(number(r["增量"]) > 1e-7 for r in main),
                "startWins": sum(x > 1e-7 for x in gains),
                "profitable": sum(number(r["新收益"]) > 1e-7 for r in rolling),
                "median": median(gains),
                "worstStart": min(gains),
            }
        )
    return {
        "portfolio": profiles,
        "proof": digest(path / "proof.json"),
        "tests": report["tested"],
        "correctionProof": digest(correction / "proof.json"),
        "passed": report["joint"],
    }


def trials(base, asof):
    return trial_files(sorted(base.glob("*/grade-*/result.json")), asof)


def trial_files(files, asof):
    summaries = []
    for path in files:
        result = read(path)
        if result["finish"] > asof:
            continue
        require(result["paper"] is True and result["minutes"] in (15, 60), "未标明本地模拟")
        run = path.parent.parent
        require(all(digest(run / f) == h for f, h in result["sources"].items()), "本地模拟输入变化")
        receipt = read(run / f"books-{result['minutes']}.json")
        opening = read(run / "books-0.json")["accounts"] if "books-0.json" in result["sources"] else {}
        if receipt["saved"] > asof or any(
            read(f)["received"] > asof for f in (path.parent / "receipts").glob("*.json")
        ):
            continue
        hours = (number(result["finish"]) / 1000 - number(result["start"])) / 3600
        require(abs(number(result["hours"]) - hours) < 1e-8 and hours > 0, "本地模拟时间异常")
        accounts = []
        for name, r in result["accounts"].items():
            if r["valid"]:
                require(abs(number(r["net"]) - number(r["perHour"]) * hours) < 1e-7, "实际观察时间未对齐")
                require(
                    abs(number(r["net"]) - number(r["gross"]) + number(r["fee"]) + number(r["funding"]))
                    < 1e-7,
                    "本地净收益未核对",
                )
            accounts.append(
                {
                    "name": name,
                    "valid": r["valid"],
                    "changed": r["changed"],
                    "trades": len(opening[name]["trades"]) if opening else len(r.get("legs", {})),
                    "issue": None if r["valid"] else r.get("error", "待核实"),
                    "net": r["net"] if r["valid"] else None,
                    "rate": r["perHour"],
                    "increment": r["increment"],
                }
            )
        summaries.append(
            {
                "start": result["start"],
                "source": "最优报价" if "records" in receipt else "深度盘口",
                "minutes": result["minutes"],
                "accounts": accounts,
                "proof": digest(path),
            }
        )
    return summaries


def snapshot(root, asof):
    path = root / "settled/factor-study/iteration/minute-fills/pressure-gain/entry-starts-146"
    if not (path / "proof.json").is_file():
        return None
    cert = read(path / "proof.json")
    plan = json.loads(inspected(path.with_suffix(".json"), cert["plan"]))
    if asof < plan["issued_ms"]:
        return None
    serialized = {
        "study": 146,
        "paper": True,
        "hours": 34896,
        "proof": digest(path / "proof.json"),
        "portfolio": compare_windows(
            table(path, "accounts.csv", cert["files"]),
            table(path, "decisions.csv", cert["files"]),
            plan["design"]["规模"],
        ),
        "forward": trials(root / "live/public-forecast-147", asof)
        + trial_files(sorted((root / "live/forward-top-161").glob("grade-*/result.json")), asof),
        "diagnostics": diagnostics(root, asof),
        "monthly": monthly(path.parent, asof, plan["design"]["规模"]),
        "target": target_panel(path.parent, asof),
        "entries": entries_panel(path.parent, asof),
        "cashExit": cash_comparison(path.parent, asof),
        "depth": forward_panel(root, path.parent, asof),
        "capital": capital_board.snapshot(path.parent, asof),
        "carry": carry_board.snapshot(path.parent, asof),
        "observation": observation_board.snapshot(root, path.parent, asof),
        "recent": recent_board.snapshot(path.parent, asof),
        "catalog": catalog_board.snapshot(root.parent,path.parent,asof),
    }
    validate(serialized)
    return serialized


def validate(data):
    capital_board.validate(data.get("capital"))
    carry_board.validate(data.get("carry"))
    observation_board.validate(data.get("observation"))
    recent_board.validate(data.get("recent"))
    catalog_board.validate(data.get("catalog"))
    validate_panels(data)
    validate_replays(data)
    require(data["paper"] is True and data["study"] == 146 and data["hours"] == 34896, "研究范围发生变化")
    require([v["size"] for v in data["portfolio"]] == [1, 1.25, 1.5, 1.75, 2], "仓位对照不完整")
    monthly_profiles = (data.get("monthly") or {}).get("portfolio", [])
    if monthly_profiles:
        require(
            [v["size"] for v in monthly_profiles] == [v["size"] for v in data["portfolio"]],
            "不同版本仓位不齐",
        )
        for fixed, adaptive in zip(data["portfolio"], monthly_profiles, strict=True):
            require(abs(fixed["original"] - adaptive["original"]) < 1e-6, "固定与切换版本的原始对照不同")
            require(0 <= adaptive["profitable"] <= 36, "盈利起点计数异常")
    for v in data["portfolio"] + monthly_profiles:
        require(abs(number(v["net"]) - number(v["rate"]) * data["hours"]) < 1e-7, "候选净收益不符")
        require(abs(number(v["original"]) - number(v["beforeRate"]) * data["hours"]) < 1e-7, "原版净收益不符")
        require(abs(v["net"] - v["original"] - number(v["increment"])) < 1e-7, "候选增量不符")
        require(0 <= v["startWins"] <= 36 and 0 <= v["stressWins"] <= 16, "统计数量异常")
    for trial in data["forward"]:
        require(len(trial["accounts"]) == 4 and trial["minutes"] in (15, 60), "模拟对照数量异常")
        base = trial["accounts"][0]
        for row in trial["accounts"]:
            if row["valid"] and base["valid"]:
                require(row["changed"] or abs(number(row["increment"])) < 1e-7, "相同成交错误计入收益改善")
                require(
                    abs(number(row["net"]) - number(base["net"]) - number(row["increment"])) < 1e-7,
                    "模拟增量未核对",
                )
