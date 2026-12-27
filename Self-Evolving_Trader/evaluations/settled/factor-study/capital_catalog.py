from __future__ import annotations
from pathlib import Path
import sys
import math
import csv
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from microstructure.watch import atomic_json
from sim.forward_report import LABELS

LIVE = Path("evaluations/live")
STATE = LIVE / "forward-desk"
ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")
STUDY = ROOT / "capacity-check"
OTHER = ROOT / "stress-2022"
SOURCE = STATE / "initial-limits"
PANEL = LIVE / "funds"
FIRST = 1798358400
END = 1798380000
MODELS = ("regime-half", "relative-ratio-buffer")
SIZES = (500, 1000, 2500, 5000, 10000)


def rows(file):
    with file.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_result(file, key):
    data = read(file)
    assert all(digest(file.parent / k) == v for k, v in data[key].items())
    return data


def historical():
    proof = load_result(STUDY / "manifest.json", "files")
    intervals = load_result(STUDY / "horizon.json", "files")
    old = load_result(OTHER / "sizing/assessment.json", "files")
    checks = load_result(OTHER / "complete-signal/summary.json", "tables")
    assert (
        proof["proof"] == digest(ROOT / "capacity-check.json")
        and proof["missing"] == 0
        and proof["rows"] == 4860
    )
    assert intervals["base"] == digest(STUDY / "manifest.json")
    assert old["tests"] == 300 and old["inputs"] == digest(OTHER / "sizing/registry.json")
    assert checks["open_cases"] == 15100 and checks["missing"] == 0
    availability = rows(OTHER / "complete-signal/coverage.csv")
    assert sum(int(q["完整信号"]) for q in availability) == 1515
    earlier = {(q["策略"], q["情景"], int(q["上限"])): q for q in rows(OTHER / "sizing/summary.csv")}
    records = []
    for item in rows(STUDY / "summary.csv"):
        model = item["策略"]
        tier = item["情景"]
        balance = int(item["本金"])
        limit = int(item["上限"])
        assert limit in SIZES and balance in (10000, limit) and model in MODELS
        earlier_result = earlier[model, tier, limit] if balance == 10000 else None

        def amount(k):
            return float(item[k])

        records.append(
            dict(
                id=model,
                name=LABELS[model],
                tier=tier,
                initial=balance,
                limit=limit,
                rate=amount("连续每小时"),
                worst=amount("最低路径"),
                restarted=amount("按年重置每小时"),
                annual=amount("最差年度回撤"),
                draw=amount("连续最差回撤"),
                day=amount("最差日"),
                month=amount("最差三十日"),
                below=amount("最长未恢复小时"),
                blocked=amount("受限率"),
                gap=amount("目标金额偏离率"),
                early=float(earlier_result["每小时"]) if earlier_result else None,
                early_risk=float(earlier_result["最差回撤"]) if earlier_result else None,
            )
        )
    assert len(records) == 36
    return records


def live(stop):
    active = SOURCE / str(stop)
    trial = load_result(active / "outcome.json", "files")
    plan = read(SOURCE / "tranches.json")
    assert trial["through"] == stop and trial["proof"] == digest(SOURCE / "tranches.json")
    assert trial["protocol"] == digest(ROOT / "early-budget-live.json")
    assert plan["issued_ms"] < 1000 * FIRST and trial["hours"] == (stop - FIRST) // 3600
    assert load_result(LIVE / f"forward-review/snapshots/{stop}/summary.json", "files")["through"] == stop
    actual = rows(active / "accounts.csv")
    assert len(actual) == 6
    data = []
    for r in actual:
        uid = r["策略"]
        recorded = plan["pairs"][r["编号"]]
        assert recorded["name"] == uid and recorded["ceiling"] == int(r["上限"])

        def n(k):
            return float(r[k])

        paid = math.fsum(n(k) for k in ("价差滑点", "手续费", "资金费", "退出成本"))
        assert abs(n("中间价损益") - paid - n("净收益")) < 1.0e-6
        horizon = int(r["小时"])
        assert horizon == trial["hours"]
        data.append(
            dict(
                id=uid,
                name=LABELS[uid],
                limit=int(r["上限"]),
                gross=n("初始总持仓"),
                direction=n("初始净持仓"),
                count=int(r["初始持仓数"]),
                trades=int(r["成交数"]),
                rate=n("每小时") if horizon else None,
                net=n("净收益") if horizon else None,
                draw=n("最大回撤") if horizon else None,
                expenses=round(paid, 8) if horizon else None,
            )
        )
    return data


def build(stop):
    assert FIRST <= stop <= END and stop % 3600 == 0
    folder = PANEL / "snapshots" / str(stop)
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    names = {
        "history.csv": STUDY / "summary.csv",
        "early.csv": OTHER / "sizing/summary.csv",
        "simulation.csv": SOURCE / str(stop) / "accounts.csv",
        "coverage.csv": OTHER / "complete-signal/coverage.csv",
    }
    annual = historical()
    actual = live(stop)
    for k, v in names.items():
        path = folder / k
        if not path.exists():
            path.write_bytes(v.read_bytes())
        assert digest(path) == digest(v)
        files[k] = digest(path)
    report = dict(
        through=stop,
        first=FIRST,
        period=(stop - FIRST) // 3600,
        paper=True,
        initial=10000,
        rows=actual,
        history=annual,
        method=digest(ROOT / "early-budget-live.json"),
        files=files,
    )
    snapshot = folder / "summary.json"
    frozen(snapshot, report)
    latest = PANEL / "latest.json"
    if not latest.exists() or read(latest)["through"] <= stop:
        atomic_json(latest, dict(through=stop, sha256=digest(snapshot)))
    print(stop, len(annual), len(actual), digest(snapshot))


if __name__ == "__main__":
    build(int(sys.argv[1]))
