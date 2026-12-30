from __future__ import annotations

import json

import numpy as np

from .capital_board import chronology
from .carry_board import matrix
from .group_ledger import read
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table


def verified(home, name, asof):
    path = home / name
    proof = path / "proof.json"
    if not proof.is_file() or proof.stat().st_mtime_ns // 1000000 > asof:
        return None
    v = read(proof)
    plan = json.loads(inspected(path.with_suffix(".json"), v["plan"]))
    if plan["issued_ms"] + 1000 * v["elapsed"] > asof:
        return None
    return plan["design"], v["files"], path, digest(proof)


def trace(ledger, clock, account):
    require(ledger.shape == (5, 28) and len(clock) == 5 and int(account["状态"]) == 0, "近期账户结算不完整")
    control = chronology(80, ledger[:, :17], np.zeros(len(ledger), dtype=bool), clock, 10)
    require(
        abs(control["net"] - number(account["净额"])) < 1e-6
        and abs(control["perHour"] - number(account["每小时"])) < 1e-7,
        "连续现金或小时净额异常",
    )
    np.testing.assert_allclose(ledger[1:, 17], ledger[:-1, 18], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ledger[1:, 21], ledger[:-1, 20], rtol=0, atol=1e-6)
    np.testing.assert_allclose(ledger[:, 18] - ledger[:, 17], ledger[:, 19], rtol=0, atol=1e-6)
    require(
        not ledger[0, 21]
        and not ledger[-1, 20]
        and abs(ledger[0, 17] - 80) < 1e-6
        and abs(ledger[-1, 18] - control["closing"]) < 1e-6,
        "期初或期末仍有风险敞口",
    )
    return [
        {
            "start": int(t),
            "cash": float(r[13]),
            "equity": float(r[19]),
            "balance": float(r[1]),
            "gross": float(r[2]),
            "fees": float(r[3]),
            "funding": float(r[4]),
            "orders": int(r[5]),
            "trigger": int(r[12]),
            "hit": bool(min(r[13], r[19]) >= 10),
        }
        for t, r in zip(clock, ledger, strict=True)
    ]


def snapshot(home, asof):
    inputs = [
        verified(home, k, asof)
        for k in ("calendar-extension-229", "reentry-loss-room-230", "capped-reentry-232")
    ]
    if not all(inputs):
        return None
    (baseline, base_files, base, _), (long, long_files, years, _), (rule, files, folder, study) = inputs
    require(
        baseline["终点"] * 1000 <= asof
        and baseline["天数"] == 5
        and rule["模式"] == long["模式"]
        and rule["主项"] == long["主项编号"] == 1
        and not rule["实盘"],
        "最新评估范围或条件变化",
    )
    clock = np.arange(baseline["起点"], baseline["终点"], 86400)
    rows = table(folder, "accounts.csv", files)
    totals = table(years, "accounts.csv", long_files)
    profiles = []
    with matrix(base, base_files, "ledger.npz") as old, matrix(folder, files, "days.npz") as recent:
        grouped = {tuple(k): d for k, d in zip(old["jobs"], old["days"], strict=True)}
        for env in (0, 1):
            tests = []
            for mode in (0, 1):
                (account,) = [
                    v
                    for v in rows
                    if (int(v["天数"]), int(v["候选"]), int(v["环境"]), number(v["复投"]), int(v["模式"]))
                    == (5, 1, env, 0.25, mode)
                ]
                (full,) = [
                    v
                    for v in totals
                    if v["起始月"] == "全程"
                    and (int(v["环境"]), int(v["剔除"]), int(v["名单"]), int(v["模式"])) == (env, 0, 0, mode)
                ]
                require(int(full["状态"]) == 0 and int(full["结清天数"]) == 1453, "长期结果不可比")
                details = recent[f"5-1-{env}-0.25-{mode}"]
                if not mode:
                    np.testing.assert_allclose(
                        details[:, :23], grouped[0, 1, env, 1, 0.25, 2, 0], rtol=0, atol=1e-6
                    )
                tests.append(
                    {
                        "mode": mode,
                        "days": trace(details, clock, account),
                        "net": number(account["净额"]),
                        "rate": number(account["每小时"]),
                        "hits": int(account["双达标日"]),
                        "draw": number(account["回撤"]),
                        "cuts": int(account["缩量"]),
                        "longNet": number(full["整段净额"]),
                        "longRate": number(full["每小时"]),
                    }
                )
            profiles.append({"env": env, "accounts": tests})
    return {
        "paper": True,
        "study": 232,
        "proof": study,
        "profiles": profiles,
        "from": int(clock[0]),
        "through": int(baseline["终点"]),
    }


def validate(data):
    if data is None:
        return
    require(
        data["paper"]
        and data["study"] == 232
        and data["through"] - data["from"] == 5 * 86400
        and [x["env"] for x in data["profiles"]] == [0, 1],
        "近期验证时段错误",
    )
    for profile in data["profiles"]:
        require([r["mode"] for r in profile["accounts"]] == [0, 1], "重开对照不完整")
        for v in profile["accounts"]:
            days = v["days"]
            require(
                len(days) == 5 and 0 <= v["draw"] <= 100 and v["hits"] == sum(d["hit"] for d in days),
                "近期盈利记录不符",
            )
            cash = 80.0
            for i, d in enumerate(days):
                cash += number(d["cash"])
                require(
                    d["start"] == data["from"] + i * 86400
                    and abs(cash - d["balance"]) < 1e-6
                    and abs(d["cash"] - d["gross"] + d["fees"] + d["funding"]) < 1e-6
                    and d["hit"] == (min(d["cash"], d["equity"]) >= 10)
                    and d["trigger"] in (-1, 0, 1),
                    "近期日结资金有误",
                )
            require(
                abs(cash - 80 - v["net"]) < 1e-6
                and abs(v["net"] - v["rate"] * 120) < 1e-6
                and abs(sum(d["equity"] for d in days) - v["net"]) < 1e-6
                and abs(v["longRate"] * 1453 * 24 - v["longNet"]) < 1e-6,
                "历史与近期收益口径不符",
            )
