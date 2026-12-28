from __future__ import annotations
from pathlib import Path
import time
import sys
import csv
import math
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc
from pressure_six_paper import (
    ROOT,
    BEGIN,
    STOP,
    NAMES,
    SPEC,
    OBSERVATION,
    register,
    witness,
    replay_one,
    observed_depth,
    depth_fill,
    adjusted,
    initial,
    history,
    funding,
)
from pressure_audit import HOME

PLAN = HOME / "book-verification-94.json"
KEY = "2dfcd73a4a5093ccef3dca182e2f7b4cb721a7478b9462ccf7cfdce2ebf92440"
SET = read(PLAN)["design"]
STORE = Path("evaluations/live/rotation-notes")
ELEMENTS = {
    "权重": -1,
    "期初仓位": 0,
    "原始目标": 1,
    "退出约束": 2,
    "风险约束": 3,
    "期末仓位": 4,
    "成交量": 5,
    "成交参考价": 6,
    "手续费": 12,
    "资金费": 13,
    "风险限制": 18,
    "成交": 19,
    "未完成": 20,
    "记录数": 21,
    "首次时间": 22,
    "末次时间": 23,
}


def previous(t, trial):
    books = {}
    if t == BEGIN:
        return books, None
    source = ROOT / "outcomes" / str(t)
    proof = read(source / "report.json")
    assert proof["through"] == t and proof["trial"] == trial
    for stamp in range(BEGIN, t, 3600):
        panel, base, row, seen = witness(stamp, trial, False)
        _, _, link = replay_one(stamp, books, panel, base, row)
        assert proof["links"][(stamp - BEGIN) // 3600] == dict(**link, receipt=seen)
    file = source / "summary.csv"
    assert digest(file) == proof["tables"][file.name]
    with file.open(encoding="utf-8-sig") as f:
        lines = list(csv.DictReader(f))
    assert len(lines) == len(books) == 30
    for r in lines:
        wallet = books[int(r["模型"]), int(r["延迟"]), int(r["复投"])]
        assert abs(wallet.cash - float(r["期末"])) < 1.0e-7
    return books, digest(source / "report.json")


def at_open(t, trial):
    books, prior = previous(t, trial)
    targets, base, row, seen = witness(t, trial, False)
    depth = observed_depth(t, row)
    mid = depth[3]
    rate, signed = funding(t)
    reference = history(t)[-1, :, 3]
    current = np.column_stack((mid, mid, rate, row["volume"], row["tick"], np.ones_like(mid), reference))
    cap = np.array(base["capacities"]["180"])
    risk = base["safety"]["8"]
    trades = []
    for invest in SPEC["复投"]:
        for code, scale, threshold, paired, label in SPEC["模型"]:
            wallet = books.get((code, 0, invest), initial())
            weight = np.asarray(targets[str(code)])
            if paired:
                budget = 0.98 * (wallet.cash if invest else min(wallet.cash, 10000.0))
                weight = adjusted(
                    np.asarray(targets["13"]), weight, wallet.held, mid, budget, cap, paired, np.zeros(5)
                )
            plan = dict(weights=weight, due=True, threshold=threshold, safety=8, reinvest=invest, lag=180)
            _, values = depth_fill(t, wallet, plan, current, row, cap, risk, depth)
            for j, symbol in enumerate(NAMES):
                selected = {
                    key: float(weight[j] if index == -1 else values[j, index])
                    for key, index in ELEMENTS.items()
                }
                assert all(math.isfinite(v) for v in selected.values())
                trades.append(
                    dict(
                        code=code,
                        reinvest=invest,
                        symbol=symbol,
                        mid=float(mid[j]),
                        delay=int(depth[1][j]),
                        observation=selected,
                    )
                )
    return dict(
        when=t,
        trial=trial,
        previous=prior,
        archive=seen,
        depth=depth[4],
        funding=signed,
        minute=digest(OBSERVATION / "tape" / str(t) / "receipt.json"),
        lines=trades,
        plan=KEY,
        source=digest(Path(__file__)),
    )


def checkpoint(t, trial, write):
    file = STORE / "fills" / f"{t}.json"
    state = at_open(t, trial)
    if write and not file.exists():
        now = time.time_ns() // 1000000
        assert t * 1000 <= now < (t + 900) * 1000 and now >= t * 1000 + max(
            x["delay"] for x in state["lines"]
        )
        frozen(file, dict(**state, registered=now))
    saved = read(file)
    assert t * 1000 <= saved.pop("registered") < (t + 900) * 1000 and state == saved
    trades = state["lines"]
    assert len(trades) == 200
    active = [
        (a["symbol"], round(a["observation"]["成交量"], 7), round(a["observation"]["成交参考价"], 9))
        for a in trades
        if a["code"] == 52 and not a["reinvest"] and a["observation"]["成交"]
    ]
    print("盘口复核", utc(t), len(trades), digest(file), active)
    return trades, digest(file)


def verify(t, trial):
    prior = t - 3600
    trades, opening = checkpoint(prior, trial, False)
    folder = ROOT / "outcomes" / str(t)
    report = read(folder / "report.json")
    assert (
        report["through"] == t
        and report["trial"] == trial
        and report["tables"]["coins.csv"] == digest(folder / "coins.csv")
    )
    with (folder / "coins.csv").open(encoding="utf-8-sig") as f:
        actual = {
            (int(r["模型"]), int(r["复投"]), r["合约"]): r
            for r in csv.DictReader(f)
            if int(r["起点"]) == prior and int(r["延迟"]) == 0
        }
    assert len(actual) == len(trades)
    diff = {key: 0.0 for key in ELEMENTS}
    for entry in trades:
        match = actual[entry["code"], entry["reinvest"], entry["symbol"]]
        assert int(float(match["盘口毫秒"])) == entry["delay"]
        for key, value in entry["observation"].items():
            error = abs(value - float(match[key]))
            assert math.isfinite(error) and error < 1.0e-7, (key, value, match[key])
            diff[key] = max(diff[key], error)
    proof = dict(
        through=t,
        original=opening,
        settlement=digest(folder / "report.json"),
        source=digest(Path(__file__)),
        rows=len(trades),
        maxError=diff,
    )
    filename = STORE / "settled" / f"{t}.json"
    frozen(filename, proof)
    print("小时一致性", utc(t), max(diff.values()), digest(filename))


def run(t):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    trial = register(False)
    assert trial == SET["试验"] and [BEGIN, STOP] == SET["时段"] and BEGIN <= t <= STOP and t % 3600 == 0
    if t < STOP:
        checkpoint(t, trial, True)
    if t > BEGIN:
        verify(t, trial)


if __name__ == "__main__":
    run(int(sys.argv[1]))
