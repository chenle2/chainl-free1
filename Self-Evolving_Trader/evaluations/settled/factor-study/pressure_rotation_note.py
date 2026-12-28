from __future__ import annotations
import time
from pathlib import Path
import csv
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from pressure_six_paper import register, witness, ROOT as ACCOUNTS, NAMES
from pressure_audit import HOME

ROOT = Path("evaluations/live/rotation-notes")
SPEC = HOME / "allocation-notes-93.json"
KEY = "f61319de3307f47388381f8745351e39ca1752af13f204ab5281fe37559822ca"
PLAN = read(SPEC)["design"]


def materials(t):
    assert PLAN["开始"] <= t < PLAN["截止"] and t % 3600 == 0
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    trial = register(False)
    assert trial == PLAN["试验"]
    weights, _, _, seal = witness(t, trial, False)
    path = Path(__file__).parent / "observations" / str(t)
    signed = read(path / "issued.json")
    receipt = read(path / "receipt.json")
    assert signed["time"] == t and signed["issued_ms"] <= receipt["received"] < 1000 * t
    assert digest(path / "issued.json") == receipt["sha256"]
    for f, h in signed["sha256"].items():
        assert digest(path / f) == h
    with (path / "factors.csv").open(encoding="utf-8-sig") as f:
        table = csv.reader(f)
        labels = next(table)
        values = {r[2]: r for r in table}
    assert set(values) == set(NAMES)
    assert all(r[0] == utc(t) and r[1] == utc(t - 3600) for r in values.values())
    filters = PLAN["信号列"]
    numbers = np.asarray([[float(values[n][j]) for j in filters] for n in NAMES])
    changes = np.asarray(weights["52"]) - np.asarray(weights["13"])
    add = np.maximum(-changes, 0.0)
    remove = np.maximum(changes, 0.0)
    assert abs(add.sum() - remove.sum()) < 1.0e-8
    actual = float(add.sum())
    headers = [labels[i] for i in filters]
    active = actual > PLAN["差异门槛"]
    analysis = dict(active=active, transfer=actual, input=receipt["sha256"], seal=seal, labels=headers)
    if not active:
        return dict(**analysis, prefer=13, votes=0, reason="空头目标没有变化，保持原比例")
    newer = add @ numbers / add.sum()
    older = remove @ numbers / remove.sum()
    count = int((newer > older + 1.0e-9).sum())
    selected = 13 if count >= 3 else 105 if count == 2 else 52
    flags = {s: float(a) for s, a in zip(NAMES, changes, strict=True) if abs(a) > 1.0e-9}
    story = {
        13: "新增空头的相对买盘和趋势存在冲突，先保持原比例",
        105: "相反证据并存，观察较小幅度的调权",
        52: "反向信号较少，保留事前调权策略",
    }
    return dict(
        **analysis,
        changes=flags,
        increased=newer.tolist(),
        reduced=older.tolist(),
        votes=count,
        prefer=selected,
        reason=story[selected],
        alternative="若高买盘随后快速反转，减少空头会失去收益。核对三种成交约束、资金费及实际仓位后再评价。",
    )


def prior(t):
    seen = []
    for past in range(PLAN["开始"] + 3600, t, 3600):
        path = ACCOUNTS / "outcomes" / str(past)
        proof = read(path / "report.json")
        assert proof["through"] == past and proof["trial"] == PLAN["试验"]
        file = path / "hours.csv"
        assert digest(file) == proof["tables"][file.name]
        with file.open(encoding="utf-8-sig") as f:
            actual = [
                r
                for r in csv.DictReader(f)
                if int(r["起点"]) == past - 3600
                and int(r["模型"]) == 52
                and int(r["复投"]) == 0
                and int(r["延迟"]) == 180
            ]
        assert len(actual) == 1
        note = read(ROOT / "before" / f"{past - 3600}.json")
        assert note["issued_ms"] < 1000 * (past - 3600)
        seen.append(
            dict(
                through=past,
                earlier=note["choice"]["prefer"],
                increment=float(actual[0]["增量"]),
                changed=int(actual[0]["成交差异"]),
                proof=digest(path / "report.json"),
            )
        )
    return seen


def seal(t, create):
    decision = materials(t)
    observations = prior(t)
    target = ROOT / "before" / f"{t}.json"
    evidence = dict(
        study=KEY,
        source=digest(Path(__file__)),
        boundary=t,
        choice=decision,
        settled=observations,
        action="只作并行复盘，保留第82轮各自的模拟指令",
    )
    receipt = read(ACCOUNTS / "witness" / f"{t}.json")
    if not target.exists() and create:
        now = time.time_ns() // 1000000
        assert receipt["received"] <= now < t * 1000
        frozen(target, dict(**evidence, issued_ms=now))
    item = read(target)
    assert receipt["received"] <= item.pop("issued_ms") < t * 1000 and item == evidence
    print(
        "事前观察",
        utc(t),
        decision["votes"],
        decision["prefer"],
        decision["transfer"],
        len(observations),
        digest(target),
    )
    return evidence


if __name__ == "__main__":
    seal(int(sys.argv[1]), True)
