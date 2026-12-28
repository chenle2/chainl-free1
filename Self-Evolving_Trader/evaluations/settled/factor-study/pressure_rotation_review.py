from __future__ import annotations
from pathlib import Path
import time
import csv
import sys
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_six_paper import ROOT, BEGIN, STOP, history, NAMES, register, EXECUTIONS
from pressure_rotation_note import ROOT as NOTES, seal
from pressure_audit import HOME

SPEC = HOME / "transfer-check-95.json"
KEY = "ca58c91a6ec64d6feb5d067c71a34e102a449d85699b74d33ab1e3bb0d3ac451"
PLAN = read(SPEC)["design"]


def gather(table, through):
    catalog = {}
    for r in table:
        t = int(r["起点"])
        key = t, int(r["模型"]), int(r["延迟"]), int(r["复投"]), r["合约"]
        assert BEGIN <= t < through and (t - BEGIN) % 3600 == 0 and key not in catalog
        catalog[key] = r
    assert len(catalog) == 600 * ((through - BEGIN) // 3600)
    return catalog


def recorded(folder, ref, name):
    f = folder / name
    assert digest(f) == ref["tables"][name]
    with f.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def details(catalog, stamp, delay, mode, left, right, symbol, prior):
    a = catalog[stamp, left, delay, mode, symbol]
    b = catalog[stamp, right, delay, mode, symbol]
    op = float(a["开盘"])
    close = float(a["收盘"])
    assert op == float(b["开盘"]) and close == float(b["收盘"])

    def gap(name):
        return float(a[name]) - float(b[name])

    older = gap("期初仓位")
    delta = gap("成交量")
    newer = gap("期末仓位")
    assert abs(older + delta - newer) < 1.0e-6
    carry = older * (close - prior)
    current = delta * (close - op)
    assert abs(carry + current - gap("行情")) < 1.0e-6
    differences = [gap(n) for n in ("时点", "价差滑点", "手续费", "资金费", "退出准备变动")]
    gain = gap("净收益")
    assert abs(gain - carry - current - sum(differences)) < 1.0e-6
    changed = abs(delta * op) > 1.0e-6
    held = max(abs(older * prior), abs(newer * close)) > 1.0e-6
    return [
        gap("权重"),
        older * prior,
        delta * op,
        newer * close,
        int(changed),
        int(held),
        carry,
        current,
        *differences,
        gain,
    ]


def review(through):
    assert digest(SPEC) == KEY and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
    trial = register(False)
    assert (
        PLAN["时段"] == [BEGIN, STOP]
        and BEGIN < through <= STOP
        and through % 3600 == 0
        and through <= time.time()
    )
    source = ROOT / "outcomes" / str(through)
    ref = read(source / "report.json")
    assert ref["through"] == through and ref["trial"] == trial
    catalog = gather(recorded(source, ref, "coins.csv"), through)
    ledger = recorded(source, ref, "hours.csv")
    accounts = {(int(r["起点"]), int(r["模型"]), int(r["延迟"]), int(r["复投"])): r for r in ledger}
    assert len(accounts) == len(ledger) == (through - BEGIN) // 3600 * 30
    previous = {}
    sections = []
    paths = []
    proofs = []
    for stamp in range(BEGIN, through, 3600):
        previous[stamp] = history(stamp)[-1, :, 3]
        check = NOTES / "settled" / f"{stamp + 3600}.json"
        signal = NOTES / "before" / f"{stamp}.json"
        stamp_record = read(check)
        assert stamp_record["through"] == stamp + 3600 and stamp_record["original"] == digest(
            NOTES / "fills" / f"{stamp}.json"
        )
        assert max(stamp_record["maxError"].values()) < 1.0e-7
        assert stamp_record["settlement"] == digest(ROOT / "outcomes" / str(stamp + 3600) / "report.json")
        proofs.append([stamp, digest(signal), digest(check)])
    for age in PLAN["期限"]:
        begin = through - age * 3600
        if begin < BEGIN:
            continue
        card = seal(begin, False)["choice"]
        recommendation = card["prefer"]
        for delay in EXECUTIONS:
            for capital in (0, 1):
                for left, right in PLAN["比较组"]:
                    header = [begin, through, age, delay, capital, left, right, recommendation, card["votes"]]
                    coins = []
                    delta = 0.0
                    for h in range(begin, through, 3600):
                        a = accounts[h, left, delay, capital]
                        b = accounts[h, right, delay, capital]
                        hourly = float(a["净收益"]) - float(b["净收益"])
                        values = []
                        for j, name in enumerate(NAMES):
                            line = details(catalog, h, delay, capital, left, right, name, previous[h][j])
                            sections.append([*header, h, name, *line])
                            values.append(line)
                        assert abs(sum(x[-1] for x in values) - hourly) < 1.0e-6
                        coins.extend(values)
                        delta += hourly
                    matrix = np.array(coins)
                    start = float(accounts[begin, left, delay, capital]["期初"]) - float(
                        accounts[begin, right, delay, capital]["期初"]
                    )
                    end = float(accounts[through - 3600, left, delay, capital]["期末"]) - float(
                        accounts[through - 3600, right, delay, capital]["期末"]
                    )
                    assert abs(start + delta - end) < 1.0e-6
                    position = matrix[:20, 1]
                    effect = matrix[:, 6:].sum(0)
                    action = np.count_nonzero(matrix[:, 4])
                    held = np.count_nonzero(matrix[:, 5])
                    relevant = recommendation in (left, right) and bool(action or held)
                    excess = delta * (1 if recommendation == left else -1) if relevant else 0.0
                    paths.append(
                        [
                            *header,
                            start,
                            end,
                            abs(position).sum(),
                            action,
                            held,
                            *effect,
                            int(relevant),
                            excess,
                        ]
                    )
    target = NOTES / "review" / str(through)
    target.mkdir(parents=True, exist_ok=True)
    prefix = "起点 结算 观察小时 延迟 复投 前者 后者 事前选择 冲突因子数 "
    terms = "原仓行情 调仓行情 时点 价差滑点 手续费 资金费 退出准备 净增量"
    outputs = {}
    for file, cols, rows in [
        (
            "pairs",
            prefix + "原账户差 终值差 期初仓位差 成交差异 持仓差异 " + terms + " 涉及事前选择 选择相对收益",
            paths,
        ),
        (
            "coins",
            prefix + "当小时 合约 权重差 初始敞口差 成交名义差 期末敞口差 成交差异 持仓差异 " + terms,
            sections,
        ),
    ]:
        fn = target / (file + ".csv")
        assert all(len(r) == len(cols.split()) for r in rows)
        if not fn.exists():
            write_csv(fn, cols.split(), rows)
        with fn.open(encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            assert next(reader) == cols.split()
            for unit, row in zip(reader, rows, strict=True):
                for expected, value in zip(unit, row, strict=True):
                    if isinstance(value, str):
                        assert expected == value
                    else:
                        assert abs(float(expected) - value) < 1.0e-7
        outputs[fn.name] = digest(fn)
    frozen(
        target / "receipt.json",
        dict(
            through=through,
            plan=KEY,
            source=digest(Path(__file__)),
            accounts=digest(source / "report.json"),
            references=proofs,
            files=outputs,
        ),
    )
    print("已复核", through, len(paths), len(sections), digest(target / "receipt.json"))


if __name__ == "__main__":
    review(int(sys.argv[1]))
