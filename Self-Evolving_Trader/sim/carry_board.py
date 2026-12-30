from __future__ import annotations

import io
import json
import re

import numpy as np

from .capital_board import chronology
from .group_ledger import read
from .realized_days import streak
from .regime_observation import digest
from .study_snapshot import inspected, number, require, table

RULES = ((0, 0.25, 0), (2, 0.25, 0), (2, 0.50, 0), (2, 0.25, 2))
NAMES = (
    "当日平仓 · 复投 25%",
    "浮盈隔夜 · 复投 25%",
    "浮盈隔夜 · 复投 50%",
    "浮盈隔夜 · 复投 25% · 转弱降仓",
)


def settlement_series(days, paused, times):
    require(days.shape == (len(times), 28), "持仓账本维度不符")
    result = chronology(80, days[:, :17], paused, times, 10)
    marked = days[:, 19]
    cash = days[:, 13]
    require(
        np.allclose(days[:, 18] - days[:, 17], marked, rtol=0, atol=1e-6)
        and np.allclose(days[1:, 17], days[:-1, 18], rtol=0, atol=1e-6)
        and abs(days[0, 17] - 80) < 1e-6
        and abs(days[-1, 18] - days[-1, 1]) < 1e-6
        and not days[-1, 20]
        and not days[0, 21]
        and np.allclose(days[1:, 21], days[:-1, 20], rtol=0, atol=1e-6),
        "日界持仓或净值衔接异常",
    )
    carry = days[:, 20] > 0
    require(
        not (carry & paused).any()
        and not (days[paused, 21] > 0).any()
        and np.allclose(days[~carry, 18], days[~carry, 1], rtol=0, atol=1e-6),
        "空仓时有浮动损益",
    )
    idle = (days[:, 5] == 0) & (days[:, 21] == 0)
    require(not np.any(idle & ((abs(cash) > 1e-6) | (abs(marked) > 1e-6))), "无持仓或成交时余额变动")
    both = (cash >= 10) & (marked >= 10)
    cash_only = (cash >= 10) & ~both
    labels = np.select(
        [paused, idle, both, cash_only, marked >= 10, cash > 0], ["P", "I", "T", "C", "E", "G"], default="L"
    )
    result.update(
        start=int(times[0]),
        status="".join(labels),
        hits=int(both.sum()),
        streak=streak(both)[0],
        cashHits=int((cash >= 10).sum()),
        equityHits=int((marked >= 10).sum()),
        worstCash=float(cash.min()),
        worst=float(marked.min()),
        overnights=int(carry.sum()),
        floating={str(i + 1): round(float(days[i, 18] - days[i, 1]) * 10000) for i in np.flatnonzero(carry)},
    )
    at = 0
    for year in result["years"]:
        end = at + year["days"]
        year["cashHits"] = year["hits"]
        year["hits"] = int(both[at:end].sum())
        year["overnights"] = int(carry[at:end].sum())
        at = end
    return result


def matrix(folder, files, name):
    return np.load(io.BytesIO(inspected(folder / name, files[name])), allow_pickle=False)


def primary(r):
    return r["剔除"] == r["名单"] == r["补单"] == "0" and r["候选"] == "1" and number(r["维护率"]) == 0.05


def panel_account(env, cfg, ledger, paused, times, rows, reference):
    hold, fraction, adjust = cfg
    subset = {
        row["起始月"]: row
        for row in rows
        if (int(row["环境"]), int(row["隔夜规则"]), number(row["复投"]), int(row["调节"])) == (env, *cfg)
    }
    main = subset["全程"]
    require(
        len(subset) == 47 and main["状态"] == "0" and int(main["起点"]) == times[0], "月初重启或全程样本缺失"
    )
    result = settlement_series(ledger, paused, times)
    checks = {
        "closing": "已结余额",
        "net": "已结净额",
        "perHour": "每小时",
        "days": "结清天数",
        "hits": "双达标日",
        "streak": "最长双达标",
        "worst": "最差净值日",
        "cashHits": "达标日",
        "overnights": "隔夜天数",
    }
    require(all(abs(result[k] - number(main[v])) < 1e-6 for k, v in checks.items()), "连续持仓指标无法复现")
    deltas = []
    for label, r in subset.items():
        old = reference[label]
        require(int(old["起点"]) == int(r["起点"]), "对照日期不符")
        if label != "全程" and r["状态"] == old["状态"] == "0":
            deltas.append(number(r["每小时"]) - number(old["每小时"]))
    result.update(
        draw=number(main["回撤"]),
        months=int(main["完整月"]),
        passed=int(main["双达标月"]),
        attempts=len(deltas),
        improved=sum(x > 1e-7 for x in deltas),
        medianChange=float(np.median(deltas)) if deltas else None,
        hold=hold,
        fraction=fraction,
        adjust=adjust,
        trades=int(main["开仓"]),
        fees=number(main["手续费"]),
        funding=number(main["资金费"]),
    )
    return result


def snapshot(home, asof):
    folder = home / "pressure-sizing-221"
    receipt = folder / "proof.json"
    if not receipt.is_file() or receipt.stat().st_mtime_ns // 1000000 > asof:
        return None
    proof = read(receipt)
    plan = json.loads(inspected(folder.with_suffix(".json"), proof["plan"]))
    if plan["issued_ms"] + 1000 * proof["elapsed"] > asof:
        return None
    design = plan["design"]
    require(
        design["本金"] == 80
        and design["杠杆"] == 2
        and design["常规倍数"] == 1.2
        and design["缩小"] == 0.9
        and design["主项"] == 2,
        "仓位设置变化",
    )
    files = proof["files"]
    rows = [r for r in table(folder, "accounts.csv", files) if primary(r)]
    with matrix(folder, files, "samples.npz") as accounts, matrix(folder, files, "state.npz") as state:
        slots = {tuple(job): i for i, job in enumerate(accounts["jobs"])}
        logs = accounts["ledger"]
        clock = state["clock"]
        flags = state["signals-1-0-0"][:, 2]
        require(
            len(slots) == len(logs)
            and len(clock) == len(flags) == 1453
            and np.isin(flags, [1, 2, 3, 4]).all(),
            "账户或参考序列缺失",
        )
    profiles = []
    with matrix(folder, files, "windows.npz") as trial:
        jobs = {tuple(job): i for i, job in enumerate(trial["jobs"])}
        series = trial["grid"]
        starts = trial["starts"]
        require(len(jobs) == len(series) and len(starts) == len(np.unique(starts, axis=0)), "重启索引重复")
        for env in (0, 1):
            base = {
                r["起始月"]: r
                for r in rows
                if (int(r["环境"]), int(r["隔夜规则"]), number(r["复投"]), int(r["调节"])) == (env, *RULES[0])
            }
            paths = []
            for cfg in RULES:
                hold, fraction, adjust = cfg
                job = (env, 0.05, 0, 1, hold, fraction, 0, adjust)
                log = logs[slots[(*job, 0)]]
                account = panel_account(env, cfg, log, flags == 4, clock, rows, base)
                if job in jobs:
                    values = series[jobs[job], starts[:, 1] == 0]
                    complete = values[values[:, 0] == 0]
                    require(len(values) == len(clock) - 29 and len(complete) > 0, "30日观察不足")
                    np.testing.assert_array_equal(starts[starts[:, 1] == 0, 0], clock[:-29])
                    require(np.array_equal(complete[:, 17] == 1, complete[:, 16] == 30), "滚动达标记录不符")
                    account["rolling"] = {
                        "windows": len(values),
                        "complete": len(complete),
                        "passed": int(complete[:, 17].sum()),
                        "streak": int(complete[:, 16].max()),
                        "hits": int(complete[:, 15].max()),
                        "medianNet": float(np.median(complete[:, 5])),
                    }
                paths.append(account)
            profiles.append({"env": env, "accounts": paths})
    return {
        "paper": True,
        "study": 221,
        "scale": 10000,
        "initial": 80,
        "target": 10,
        "labels": list(NAMES),
        "profiles": profiles,
        "proof": digest(receipt),
    }


def validate(packet):
    if packet is None:
        return
    require(
        packet["study"] == 221
        and packet["paper"] is True
        and packet["initial"] == 80
        and packet["target"] == 10
        and packet["scale"] == 10000
        and tuple(packet["labels"]) == NAMES,
        "隔夜对照配置不符",
    )
    require([x["env"] for x in packet["profiles"]] == [0, 1], "缺少压力对照")
    for env in packet["profiles"]:
        series = env["accounts"]
        require(
            len(series) == len(RULES) and len({(a["start"], a["days"]) for a in series}) == 1,
            "连续账户范围不符",
        )
        for cfg, a in zip(RULES, series, strict=True):
            status = a["status"]
            require(
                cfg == (a["hold"], a["fraction"], a["adjust"])
                and len(status) == len(a["balance"]) == a["days"] == sum(y["days"] for y in a["years"]),
                "资金记录范围不符",
            )
            require(
                set(status) <= set("PITCEGL")
                and status.count("P") == a["paused"]
                and status.count("T") == a["hits"] == sum(y["hits"] for y in a["years"])
                and a["cashHits"] == a["hits"] + status.count("C")
                and a["equityHits"] == a["hits"] + status.count("E")
                and a["streak"] == max(map(len, re.findall("T+", status)), default=0),
                "双达标天数不符",
            )
            require(
                len(a["floating"]) == a["overnights"] == sum(y["overnights"] for y in a["years"])
                and all(0 < int(i) < a["days"] for i in a["floating"])
                and (a["hold"] or not a["floating"]),
                "隔夜持仓记录不符",
            )
            require(
                abs(a["balance"][-1] / 10000 - a["closing"]) < 0.00006
                and abs(a["net"] + 80 - a["closing"]) < 1e-6
                and abs(a["perHour"] * 24 * a["days"] - a["net"]) < 1e-6
                and abs(a["net"] - sum(y["net"] for y in a["years"])) < 1e-6
                and 0 <= a["draw"] <= 100
                and a["improved"] <= a["attempts"]
                and a["passed"] <= a["months"],
                "现金、回撤或重启记录不符",
            )
            if "rolling" in a:
                r = a["rolling"]
                require(
                    r["windows"] == a["days"] - 29
                    and 0 <= r["passed"] <= r["complete"] <= r["windows"]
                    and 0 <= r["streak"] <= r["hits"] <= 30,
                    "重启窗口有误",
                )
