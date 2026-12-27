from __future__ import annotations
from pathlib import Path
import sys
import time
import csv
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES
from pressure_flow import settled
from pressure_inputs import load_data
from pressure_engine import run_year
from pressure_attribution import PARTS, HOUR, PERIOD, HOLDING, review

PLAN = HOME / "losses-01.json"
KEY = "71843bb1926ad056611d9b669576f9ffaa047edaf9793ba830a7a73ae127feca"
DEST = HOME / "losses-01"
GOLD = HOME / "flow-09"
CACHE = {}
TABLE = {"hourly": HOUR, "cycles": PERIOD, "daily": PERIOD, "exits": HOLDING}
VALUE = {"hourly": 1, "cycles": 4, "daily": 4, "exits": 11}
PIVOT = {"hourly": 11, "cycles": 14, "daily": 14}
NAMES = ["原策略", "持仓趋势降波动", "急涨调减多头", "持仓复合"]
IDENTITY = "年 递补 起点 延迟 复投 版本"


def prepare(y, o):
    data = load_data(y, o, True)
    w = np.concatenate(
        [settled(data.targets[a:b, 0], data.series[i]) for i, (a, b) in enumerate(data.spans)], axis=1
    )
    CACHE[y, o] = (data, w)


def detail_year(data, phase, w, lag, invest, key, expected):
    threshold = [0.005, 0.02, 0.02, 0.01][key]
    args = [10000.0, 10000.0, invest, 7.5, 2.0, 4.0, 0.05, threshold]
    active = np.arange(len(data.clock)) % 6 == phase
    stats, hourly, _, details = run_year(data, w, active, lag, args, True)
    np.testing.assert_allclose(hourly, expected, rtol=0.0, atol=1e-6)
    report = review(data, details, phase, 6, (2.0, 7.5))
    net = report["hourly"][:, 1]
    np.testing.assert_allclose(net, hourly, rtol=0.0, atol=1e-6)
    assert abs(report["exits"][:, 11].sum() - stats[1]) < 1e-5
    return report


def summarize_one(row, vals, first):
    result = []
    net = vals[:, first]
    negative = net < -1.0e-9
    indices = np.flatnonzero(negative)
    result.extend(
        [
            len(net),
            int(negative.sum()),
            int((net > 1.0e-9).sum()),
            net.sum(),
            net[indices].sum(),
            net.min(initial=0.0),
        ]
    )
    if row == "exits":
        result.extend(
            [int(vals[:, 12].sum()), int((vals[indices, 3] > 0.0).sum()), int((vals[indices, 3] < 0.0).sum())]
        )
        return result
    by = PIVOT[row]
    losses = vals[indices]
    count = np.bincount(losses[:, by].astype(int), minlength=len(PARTS))
    assert count.sum() == len(losses)
    result.extend([int(losses[:, by + 1].sum()), *count])
    return result


def job(args):
    y, o, phase = args
    data, weights = CACHE[y, o]
    key = f"{y}-{o}-{phase}"
    folder = GOLD / key
    ref = read(folder / "verified.json")
    assert digest(folder / "verified.json") == read(GOLD / "receipts.json")["receipts"][key]
    assert all(digest(folder / f) == h for f, h in ref["files"].items())
    with (folder / "accounts.csv").open(encoding="utf-8-sig") as source:
        accts = list(csv.DictReader(source))
    with np.load(folder / "hourly.npz") as z:
        net = z["net"]
    order = {(int(r["延迟"]), int(r["复投"]), int(r["版本"])): net[i] for i, r in enumerate(accts)}
    rows = {name: [] for name in TABLE}
    records = []
    for invest in (0, 1):
        for i, title in enumerate(NAMES):
            for lag in (180, 600):
                expected = order[lag, invest, i]
                frame = detail_year(data, phase, weights[i], lag, invest, i, expected)
                base = order[lag, invest, 0]
                other = order[780 - lag, invest, i]
                prefix = [y, o, phase, lag, invest, i]
                evidence = {}
                for name, ledger in frame.items():
                    vals = ledger[:, VALUE[name]]
                    fields = summarize_one(name, ledger, VALUE[name])
                    if name != "exits":
                        if name == "hourly":
                            old, late = base, other
                        else:
                            a, b = ledger[:, 2:4].astype(int).T
                            past = np.r_[0.0, base.cumsum()]
                            delay = np.r_[0.0, other.cumsum()]
                            old = past[b] - past[a]
                            late = delay[b] - delay[a]
                        active = vals < -1.0e-9
                        fields.extend(
                            [
                                int((old[active] >= 0).sum()),
                                int((late[active] >= 0).sum()),
                                (old - vals)[active].sum(),
                                (late - vals)[active].sum(),
                            ]
                        )
                        evidence[name] = np.column_stack((ledger, old, late))
                    else:
                        evidence[name] = ledger
                    rows[name].append([*prefix, title, *fields])
                dest = DEST / "ledger" / key / f"{lag}-{invest}-{i}.npz"
                dest.parent.mkdir(exist_ok=True, parents=True)
                symbols = data.symbols[data.spans[:, 0]]
                np.savez_compressed(dest, **evidence, symbols=symbols, spans=data.spans)
                with np.load(dest, allow_pickle=False) as checked:
                    for name, table in evidence.items():
                        np.testing.assert_array_equal(checked[name], table)
                records.append([*prefix, str(dest.relative_to(DEST)), digest(dest)])
    return rows, records


def main(count):
    assert 1 <= count <= 30 and digest(PLAN) == KEY
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    started = time.time()
    prepare(2023, 0)
    demo, series = CACHE[2023, 0]
    active = np.arange(len(demo.clock)) % 6 == 0
    _, net, _, _ = run_year(
        demo, series[0], active, 180, [10000.0, 10000.0, 0, 7.5, 2.0, 4.0, 0.05, 0.005], False
    )
    printed = detail_year(demo, 0, series[0], 180, 0, 0, net)
    print("预检", [(k, len(t)) for k, t in printed.items()], flush=True)
    for y, o in CASES[1:]:
        prepare(y, o)
    pool_jobs = [(y, o, p) for y, o in CASES for p in range(6)]
    output = {t: [] for t in TABLE}
    index = []
    with ProcessPoolExecutor(max_workers=count, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(job, task) for task in pool_jobs]):
            pairs, receipts = f.result()
            index.extend(receipts)
            for name, items in pairs.items():
                output[name].extend(items)
            print("已完成", len(index), flush=True)
    assert len(index) == 480
    records = {}
    summaries = {}
    for group, rows in output.items():
        assert len(rows) == 480
        headers = IDENTITY + " 策略 数量 亏损数量 盈利数量 全部净收益 亏损合计 单次最低 毛利非负转亏"
        if group == "exits":
            headers += " 亏损多头 亏损空头"
        else:
            headers += " " + " ".join(PARTS) + " 原版不亏 另一延迟不亏 原版减现值 另一延迟减现值"
        assert all(len(row) == len(headers.split()) for row in rows)
        f = DEST / (group + ".csv")
        write_csv(f, headers.split(), sorted(rows))
        records[f.name] = digest(f)
        summaries[group] = [sum(int(r[i]) for r in rows) for i in (7, 8, 9, 13)]
    register = DEST / "index.csv"
    write_csv(register, (IDENTITY + " 路径 摘要").split(), sorted(index))
    records[register.name] = digest(register)
    frozen(
        DEST / "report.json",
        dict(
            plan=KEY,
            input=digest(GOLD / "receipts.json"),
            script=digest(Path(__file__)),
            core=digest(Path(__file__).with_name("pressure_attribution.py")),
            files=records,
            rows=summaries,
            columns={k: v + (["原策略", "另一延迟"] if k != "exits" else []) for k, v in TABLE.items()},
            sources=PARTS,
            labels=NAMES,
            workers=count,
            seconds=time.time() - started,
            method="每笔按加权平均价分摊建仓成本与资金费。成交时点按相对整点价格计算。除以太小金额的数值差外，逐期核对净损益，亏损金额阈值为1e-9。",
        ),
    )
    print(summaries)


if __name__ == "__main__":
    main(int(sys.argv[1]))
