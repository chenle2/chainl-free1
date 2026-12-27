from __future__ import annotations
import time
from pathlib import Path
import sys
import numpy as np
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from pressure_impact import CACHED, ORIGINAL, signal, verify, DIR as SOURCE, SPEC as PRIOR, LIMIT
from pressure_audit import HOME, read, frozen, tab, digest, CASES
from pressure_liquid_engine import run_year
from pressure_close_ledger import detailed, COSTS, HEAD
from pressure_attribution import review
from sim.rate_audit import write_csv

TARGET = HOME / "updated-05"
PLAN = HOME / "updated-05.json"
KEY = "65273fd70a5e251f9d89ef60b9c0f90b1ba70125460f41993be9ae63a7dc4d42"
SPEC = read(PLAN)["design"]


def inspect(db):
    y, o, wealth, continuous, model, delay, phase, initial, final, count, payment, fee = db
    source, versions, _ = CACHED[y, o]
    settings = [initial, 10000.0, wealth, 7.5, 2.0, 4.0, 0.01, LIMIT[model]]
    depth = ORIGINAL[y, o, delay, 0.01][7]
    values = versions[PRIOR["方案"].index(model)]
    stats, net, credit, tape = run_year(
        source, values, np.arange(len(values)) % 6 == phase, delay, settings, True, 1, 2, depth
    )
    assert (
        abs(initial + stats[1] - final) < 1.0e-5
        and stats[10] == count
        and abs(stats[8] - payment) < 1.0e-6
        and abs(stats[7] - fee) < 1.0e-6
    )
    book = review(source, tape, phase, 6, (2.0, 7.5))
    closed = book["exits"]
    assignment = detailed(source, tape, closed)
    np.testing.assert_allclose(net, book["hourly"][:, 1], rtol=0.0, atol=1.0e-6)
    position = TARGET / f"book/{y}-{o}/{model}-{wealth}-{continuous}-{phase}-{delay}.npz"
    position.parent.mkdir(parents=True, exist_ok=True)
    symbols = source.symbols[source.spans[:, 0]]
    np.savez_compressed(position, **book, attribution=assignment, symbols=symbols, spans=source.spans)
    with np.load(position, allow_pickle=False) as stored:
        np.testing.assert_allclose(
            stored["attribution"][:, :7].sum(1), stored["exits"][:, 11], atol=1e-6, rtol=0
        )
    lost = closed[:, 11] < -1.0e-9
    position_ref = str(position.relative_to(TARGET))
    row = [3 + continuous, y, o, phase, delay, wealth, model, position_ref, digest(position)]
    tally = [
        *row[:7],
        len(closed),
        int(lost.sum()),
        net.sum(),
        int(closed[:, 12].sum()),
        float(abs(net.sum() - closed[:, 11].sum())),
        *np.bincount(assignment[lost, 7].astype(int), minlength=7),
    ]
    return row, tally


def batches(items):
    return [inspect(item) for item in items]


def main(n):
    start = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    verify()
    for series in CASES:
        signal(series)
    scores = tab(SOURCE / "annual.csv")
    choice = scores[
        (scores.退出 == 19) & (scores.费用 == "压力") & (scores.参与率 == 0.01) & (scores.仓位上限 == 10000)
    ]
    jobs = [
        (
            r.年,
            r.递补,
            r.复投,
            r.连续,
            r.策略,
            r.延迟,
            r.起点,
            r.起始权益,
            r.结束权益,
            r.成交数,
            r.资金费,
            r.成交支出,
        )
        for r in choice.itertuples()
    ]
    assert len(jobs) == 2160
    info = []
    counts = []
    row, detail = inspect(jobs[0])
    print("样本", detail, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(batches, jobs[i : i + 8]) for i in range(0, len(jobs), 8)]):
            entries = f.result()
            for case, summary in entries:
                info.append(case)
                counts.append(summary)
            if len(counts) % 160 == 0:
                print(len(counts), flush=True)
    assert len(info) == 2160
    prefix = "类型 年 递补 起点 延迟 复投 方案 "
    files = {}
    for label, cols, rows in [
        ("index", "路径 摘要", info),
        ("losses", "总平仓数 亏损平仓 净收益 毛利非负转亏 最大偏差 " + " ".join(COSTS), counts),
    ]:
        f = TARGET / (label + ".csv")
        write_csv(f, (prefix + cols).split(), sorted(rows))
        files[f.name] = digest(f)
    frozen(
        TARGET / "overview.json",
        dict(
            program=digest(Path(__file__)),
            version=KEY,
            sources=digest(SOURCE / "evidence.json"),
            context=digest(HOME / "attribution-03/summary.json"),
            methods=dict(zip(map(str, SPEC["版本"]), SPEC["名称"])),
            fields=HEAD,
            labels=COSTS,
            ledgers=len(info),
            files=files,
            elapsed=time.time() - start,
        ),
    )
    print("重算", len(info), sum(c[7] for c in counts), sum(c[8] for c in counts), max(c[11] for c in counts))


if __name__ == "__main__":
    main(int(sys.argv[1]))
