from __future__ import annotations

import io

import numpy as np

from .group_ledger import read
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table

PROFILES = ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 1), (1, 6, 1), (2, 6, 1))
LABELS = (
    "不暂停",
    "双环境参考",
    "双环境参考并预热",
    "双环境预热与日损上限",
    "压力参考并预热",
    "压力预热与日损上限",
)


def chronology(cash, ledger, paused, stamps, target):
    from .realized_days import streak

    require(
        len(ledger) == len(stamps) == len(paused) > 0 and ledger.ndim == 2 and ledger.shape[1] == 17,
        "逐日记录数量不符",
    )
    require(
        abs(ledger[0, 0] - cash) < 1e-7 and (ledger[:, 1] > 0).all() and np.all(np.diff(stamps) == 86400),
        "账户本金或日界不符",
    )
    require(np.allclose(ledger[1:, 0], ledger[:-1, 1], atol=1e-6, rtol=0), "逐日期初不匹配")
    net = ledger[:, 13]
    require(np.allclose(net, ledger[:, 1] - ledger[:, 0], atol=1e-6, rtol=0), "资金未核平")
    require(np.allclose(net, ledger[:, 2] - ledger[:, 3] - ledger[:, 4], atol=1e-6, rtol=0), "费用未核平")
    require(not ledger[paused, 5].any() and not (np.abs(net[paused]) > 1e-7).any(), "停开期出现成交")
    years = ((stamps + 28800) // 86400).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    rows = []
    for year in np.unique(years):
        mask = years == year
        group = ledger[mask]
        rows.append(
            {
                "year": int(year),
                "days": len(group),
                "opening": float(group[0, 0]),
                "closing": float(group[-1, 1]),
                "net": float(net[mask].sum()),
                "fees": float(group[:, 3].sum()),
                "funding": float(group[:, 4].sum()),
                "trades": int(group[:, 5].sum()),
                "paused": int(paused[mask].sum()),
                "hits": int((net[mask] >= target).sum()),
            }
        )
    status = np.where(
        paused,
        "P",
        np.where(ledger[:, 5] == 0, "I", np.where(net >= target, "T", np.where(net > 0, "G", "L"))),
    )
    return {
        "balance": np.rint(ledger[:, 1] * 10000).astype(np.int64).tolist(),
        "status": "".join(status.tolist()),
        "years": rows,
        "days": len(net),
        "closing": float(ledger[-1, 1]),
        "net": float(net.sum()),
        "hits": int((net >= target).sum()),
        "streak": streak(net >= target)[0],
        "worst": float(net.min()),
        "bottom": float(ledger[:, 1].min()),
        "perHour": float(net.sum()) / (len(net) * 24),
        "paused": int(paused.sum()),
    }


def matches_profile(row):
    return (
        not int(row["剔除"])
        and not int(row["名单"])
        and int(row["配置"]) == 0
        and number(row["维护率"]) == 0.05
        and number(row["退出线"]) == 10.1
        and number(row["复投率"]) == 0.5
        and (int(row["日损模式"]), int(row["规则"]), int(row["预热"])) in PROFILES
    )


def profile_summary(rows, ledger, pauses, env, params, control):
    loss, mode, warm = params
    subset = {
        r["起始月"]: r
        for r in rows
        if (int(r["环境"]), int(r["日损模式"]), int(r["规则"]), int(r["预热"])) == (env, loss, mode, warm)
    }
    require(len(subset) == 47 and "全程" in subset, "资金轨迹起点不齐")
    main = subset["全程"]
    require(
        int(main["状态"]) == 0 and int(main["天数"]) == int(main["结清天数"]) == len(ledger),
        "未清算的路径不能列为完整账户",
    )
    stamps = int(main["起点"]) + np.arange(len(ledger)) * 86400
    result = chronology(80, ledger, pauses, stamps, 10.0)
    for key, label in (
        ("net", "整段净额"),
        ("closing", "已结余额"),
        ("perHour", "每小时"),
        ("bottom", "最低余额"),
        ("worst", "最差日"),
        ("hits", "达标日"),
        ("streak", "最长连续"),
        ("paused", "停开日"),
    ):
        require(abs(result[key] - number(main[label])) < 1e-6, "逐日轨迹不能还原整段成绩")
    paired = [k for k, v in subset.items() if k != "全程" and int(v["状态"]) == int(control[k]["状态"]) == 0]
    require(all(subset[k]["起点"] == control[k]["起点"] for k in paired), "起点不能配对")
    differences = [number(subset[k]["每小时"]) - number(control[k]["每小时"]) for k in paired]
    result.update(
        start=int(stamps[0]),
        draw=number(main["回撤"]),
        attempts=len(paired),
        improved=sum(v > 1e-9 for v in differences),
        medianChange=float(np.median(differences)) if paired else None,
        fees=number(main["手续费"]),
        trades=int(main["开仓"]),
    )
    return result


def snapshot(home, asof):
    path = home / "reserve-warmup-197"
    if not (path / "proof.json").exists():
        return None
    proof = read(path / "proof.json")
    plan = read(path.with_suffix(".json"))
    if asof < plan["issued_ms"] + 1000 * proof["total"]:
        return None
    require(proof["plan"] == digest(path.with_suffix(".json")), "资金计划签名不符")
    sources = proof["files"]
    rows = [r for r in table(path, "accounts.csv", sources) if matches_profile(r)]
    require(len(rows) == 2 * 47 * len(PROFILES), "资金矩阵重复或遗漏")
    with np.load(
        io.BytesIO(inspected(path / "examples.npz", sources["examples.npz"])), allow_pickle=False
    ) as archive:
        jobs = {tuple(k): i for i, k in enumerate(archive["jobs"])}
        records = archive["ledger"]
        require(len(jobs) == len(records), "明细配置存在重复")
    profiles = []
    with np.load(
        io.BytesIO(inspected(path / "before.npz", sources["before.npz"])), allow_pickle=False
    ) as before:
        for env in (0, 1):
            control = {
                r["起始月"]: r
                for r in rows
                if (int(r["环境"]), int(r["日损模式"]), int(r["规则"]), int(r["预热"])) == (env, 1, 0, 0)
            }
            items = []
            for param in PROFILES:
                cfg = (env, 0.05, 0, 10.1, 0, 0.5, *param, 0)
                matrix = records[jobs[cfg]]
                paused = before[f"0-0-{param[2]}"][param[1]]
                items.append(profile_summary(rows, matrix, paused, env, param, control))
            profiles.append({"env": env, "accounts": items})
    return {
        "profiles": profiles,
        "labels": list(LABELS),
        "paper": True,
        "proof": digest(path / "proof.json"),
        "initial": 80,
        "target": 10,
        "scale": 10000,
    }


def validate(result):
    if not result:
        return
    require(
        result["paper"] and result["initial"] == 80 and result["target"] == 10 and result["scale"] == 10000,
        "主账户口径改变",
    )
    require(
        tuple(result["labels"]) == LABELS and [v["env"] for v in result["profiles"]] == [0, 1], "压力分组不符"
    )
    for source in result["profiles"]:
        require(len(source["accounts"]) == len(LABELS), "对照组数不同")
        starts = {a["start"] for a in source["accounts"]}
        require(len(starts) == 1, "初始时点不同")
        for a in source["accounts"]:
            require(
                len(a["status"]) == len(a["balance"]) == a["days"] == sum(y["days"] for y in a["years"]),
                "逐日展示长度错误",
            )
            require(
                a["status"].count("P") == a["paused"]
                and a["status"].count("T") == a["hits"]
                and set(a["status"]) <= set("PITGL"),
                "状态统计不符",
            )
            require(
                abs(a["net"] - sum(y["net"] for y in a["years"])) < 1e-6
                and abs(a["closing"] - 80 - a["net"]) < 1e-6,
                "跨年现金有差异",
            )
            require(
                abs(a["balance"][-1] - round(a["closing"] * 10000)) <= 1
                and 0 <= a["draw"] <= 100
                and a["improved"] <= a["attempts"],
                "现金终点或回撤异常",
            )
