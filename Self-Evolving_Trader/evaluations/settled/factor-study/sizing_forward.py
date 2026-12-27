from __future__ import annotations
from pathlib import Path
import sys
import math
import csv
import time
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.live_table import write
from paired_live import OPEN, END, ROOT, BOOK, verify_plan, trial, collect
from minute_table import OUT

POLICY = OUT / "early-budget-live.json"
CODE = "8ad8023299df2b7b6932bcaef1e5095ac5f863ceb585a7d0a92b16caf88412e2"
DEST = BOOK.parent / "forward-desk/initial-limits"
FILE = DEST / "tranches.json"
SETTINGS = {"regime-half": 6, "relative-ratio-buffer": 5}


def plan():
    design = read(POLICY)
    assert digest(POLICY) == CODE and all(digest(Path(k)) == v for k, v in design["sources"].items())
    method = design["design"]
    assert method["time"] == OPEN and method["end"] == END and method["principal"] == 10000
    assert list(SETTINGS) == method["rates"]
    initial = verify_plan(OPEN)
    decision = BOOK / f"events/{OPEN}/decision.json"
    assert design["issued_ms"] < read(decision)["issued_ms"] <= initial["issued_ms"] < OPEN * 1000
    accounts = {}
    for name, uid in SETTINGS.items():
        source = initial["pairs"][str(uid)]
        first = read(decision)["targets"][name]
        assert first["weights"] == source["allocation"] and first["due"] and first["stride"] == 6
        assert all(abs(v) <= 0.2500001 for v in first["weights"].values())
        for amount in method["limits"]:
            weights = {s: qty * (amount / 10000.0) for s, qty in source["allocation"].items()}
            k = str(len(accounts))
            title = source["title"] + f" · {amount}"
            accounts[k] = dict(title=title, allocation=weights, ceiling=amount, name=name, control=uid)
    assert len(accounts) == 6
    return dict(
        at=OPEN,
        code=digest(Path(__file__)),
        terms=CODE,
        base=digest(ROOT / f"portfolio-{OPEN}.json"),
        order=digest(decision),
        pairs=accounts,
    ), initial


def verify():
    info, original = plan()
    actual = read(FILE)
    assert all(actual[k] == v for k, v in info.items())
    assert original["issued_ms"] <= actual["issued_ms"] < OPEN * 1000
    print(
        "资金比较", utc(OPEN), len(info["pairs"]), digest(FILE), round(OPEN - actual["issued_ms"] * 0.001, 2)
    )
    return actual


def seal():
    row, profile = plan()
    DEST.mkdir(exist_ok=True, parents=True)
    if not FILE.exists():
        when = time.time_ns() // 1000000
        assert profile["issued_ms"] <= when < OPEN * 1000
        frozen(FILE, dict(**row, issued_ms=when))
    verify()


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def observe(stop):
    assert OPEN <= stop <= END and (stop - OPEN) % 3600 == 0
    spec = verify()
    clock = (stop - OPEN) // 3600
    _, events, signatures = collect(stop)
    if stop == OPEN:
        folder = BOOK / f"events/{OPEN}"
        events[OPEN] = events[OPEN][0], read(folder / "decision.json"), read(folder / "funding.json"), False
        for k in ("decision.json", "funding.json"):
            signatures[str(OPEN)][k] = digest(folder / k)
    raw = ROOT / f"{OPEN}-{stop}"
    prior = read(raw / "evidence.json")
    controls = records(raw / "summary.csv")
    baseline = records(raw / "curve.csv")
    assert len(controls) == 13 and len(baseline) == 13 * clock
    assert all(digest(raw / k) == v for k, v in prior["files"].items())
    result = []
    entries = []
    marks = []
    positions = []
    fills = []
    for name, model in spec["pairs"].items():
        idx = int(name)
        summary, assets, deals, periods, sizes = trial(idx, OPEN, stop, spec, events)
        assert clock == summary[2]
        if model["ceiling"] == 10000:
            key = model["control"]
            refer = next(row for row in controls if int(row[0]) == key)
            for i in range(2, len(summary)):
                if summary[i] is None:
                    assert refer[i] == ""
                else:
                    assert abs(float(refer[i]) - summary[i]) < 1.0e-6
            same = [r for r in baseline if int(r[0]) == key]
            for observed, seen in zip(periods, same, strict=True):
                assert observed[1] == seen[1] and abs(observed[2] - float(seen[2])) < 1.0e-6
        unusual = sum(int(v[2] >= 1000 * (OPEN + 3600)) for v in deals)
        volume = math.fsum(abs(r[3] * r[4]) for r in deals if r[2] < 1000 * (OPEN + 3600))
        result.append([*summary, model["name"], model["ceiling"], unusual, volume])
        entries.extend(assets)
        marks.extend(periods)
        positions.extend(sizes)
        fills.extend(deals)
    target = DEST / str(stop)
    target.mkdir(exist_ok=True, parents=True)
    a = next(v for v in result if v[15] == "regime-half" and v[16] == 2500)
    b = next(v for v in result if v[15] == "relative-ratio-buffer" and v[16] == 5000)
    matched = a[3] > 0 and a[3] > b[3] and a[5] <= b[5] + 1.0e-8
    outputs = {}
    for k, fields, records_out in [
        (
            "accounts",
            "编号 名称 小时 净收益 每小时 最大回撤 成交数 中间价损益 价差滑点 手续费 资金费 退出成本 初始净持仓 初始总持仓 初始持仓数 策略 上限 期中调整数 首次交易额",
            result,
        ),
        ("contribution", "编号 合约 贡献", entries),
        ("orders", "编号 合约 毫秒 数量 成交价 费用 盘口摘要", fills),
        ("path", "编号 时间 本期收益 累计收益 最大回撤", marks),
        ("assets", "编号 时间 净持仓 总持仓 合约数", positions),
    ]:
        f = target / (k + ".csv")
        assert all(len(v) == len(fields.split()) for v in records_out)
        write(
            f, fields.split(), [[round(v, 8) if isinstance(v, float) else v for v in r] for r in records_out]
        )
        outputs[f.name] = digest(f)
    frozen(
        target / "outcome.json",
        dict(
            protocol=CODE,
            proof=digest(FILE),
            reference=digest(raw / "evidence.json"),
            files=outputs,
            sources=signatures,
            start=OPEN,
            through=stop,
            hours=clock,
            difference=a[3] - b[3],
            drawdown=a[5] - b[5],
            cash=a[3] < 0 and b[3] < 0 if clock else None,
            decision=matched if stop == END else None,
        ),
    )
    print("对照", clock, round(a[3], 5), round(b[3], 5), round(a[5], 6), round(b[5], 6))
    print([(r[0], r[16], round(r[13], 3), r[6], round(r[3], 3)) for r in result])


if __name__ == "__main__":
    key = sys.argv[1]
    if key == "check":
        verify()
    elif key == "seal":
        seal()
    else:
        observe(int(key))
