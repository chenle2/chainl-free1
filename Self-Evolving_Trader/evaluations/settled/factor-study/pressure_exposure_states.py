from __future__ import annotations
import sys
import time
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from pressure_audit import HOME, tab, read, digest, frozen
from sim.rate_audit import write_csv
from sim.position_signals import standardized
from pressure_inputs import CASES

PLAN = HOME / "exposure-04.json"
KEY = "d0c1240878b60b91f61bca2b5fd37d3ab86ca190af0fd262ea01d49318402d6d"
CONDITIONS = read(PLAN)["design"]["候选"]
INPUT = HOME / "attribution-03"
DEST = HOME / "exposure-04"
STATES = {}


def signals(x):
    (
        ret,
        day,
        week,
        risk,
        interest,
        positions,
        leaders,
        accounts,
        future,
        spot,
        basis,
        premium,
        funding,
        activity,
        btc,
        breadth,
    ) = np.moveaxis(x, 2, 0)
    account = standardized(positions - accounts)
    gap = standardized(positions - leaders)

    def indicators(direction):
        track = [
            np.ones_like(day, dtype=bool),
            direction * account < -0.75,
            direction * funding > 0.0005,
            direction * basis > 0.001,
            (direction * future < -0.05) & (direction * spot < -0.05),
            (interest > 0.05) & (direction * future < -0.05),
            (direction * ret > 0.09) | (direction * day > 0.18),
            (activity > 1.3) & (direction * future > 0.04) & (direction * spot <= 0),
            ((breadth - 0.5) * direction < -0.30),
            (direction * ret < -0.03) & (direction * week > 0.05),
            (direction * future > 0.03) & (direction * spot < -0.03),
            (direction * gap < -0.75),
            (interest < -0.08) & (day * direction > 0.03),
            (funding * direction > 0.0002) & (basis * direction > 0.0002),
            (risk > 0.025) & (future * direction < -0.03),
            ((breadth - 0.5) * direction < -0.3) & (interest > 0.05),
            np.any(~np.isfinite(x), axis=2),
        ]
        return np.stack(track, axis=2)

    return np.stack((indicators(-1.0), indicators(1.0)), axis=2)


def cached(y, o, metadata):
    raw = INPUT / f"context-{y}-{o}.npz"
    assert digest(raw) == metadata["files"][raw.name]
    with np.load(raw, allow_pickle=False) as f:
        data = f["state"]
        stamps = f["clock"]
        names = f["symbols"]
    flags = signals(data)
    assert flags.shape == (*data.shape[:2], 2, len(CONDITIONS))
    tokens = np.unique(names)
    groups = np.searchsorted(tokens, names)
    STATES[y, o] = flags, stamps, groups


def row_stats(raw, b, valid_mask):
    net = raw[:, 11]
    size = raw[:, 4] * raw[:, 5]
    assert (size > 0).all()
    return np.column_stack(
        (
            np.ones(len(net)),
            net < -1.0e-9,
            net > 1.0e-9,
            np.minimum(net, 0.0),
            np.maximum(net, 0.0),
            net,
            size,
            b[:, 0],
            b[:, 1],
            b[:, 2:7].sum(1),
            raw[:, 12],
            raw[:, 1] - raw[:, 0],
            valid_mask,
        )
    )


def one(job):
    y, o, group, model, flag, files = job
    active, stamps, groups = STATES[y, o]
    values = []
    sets = []
    bad = []
    for original, source, new, signature in files:
        original_path = HOME / f"losses-{group:02d}" / original
        next_path = INPUT / new
        assert digest(original_path) == source and digest(next_path) == signature
        with np.load(original_path, allow_pickle=False) as table:
            events = table["exits"]
        with np.load(next_path, allow_pickle=False) as trace:
            details = trace["attribution"]
        start, latest, ending, month = details[:, 8:12].astype(int).T
        coin = events[:, 2].astype(int)
        side = (events[:, 3] > 0).astype(int)
        key = ((stamps[start] // 3600) * 256 + groups[month, coin]) * 2 + side
        conditions = active[start, coin, side]
        next_conditions = active[latest, coin, side]
        matched = conditions == next_conditions
        mark = row_stats(events, details, latest != start)
        values.append(mark)
        sets.append(np.column_stack([key, side, conditions, next_conditions, matched]))
        bad.append((events[:, 11] < -1.0e-9).sum())
    sample = np.vstack(values)
    cases = np.vstack(sets)
    assert sample[:, 1].sum() == sum(bad)
    output = []
    for direction in [0, 1]:
        keep = cases[:, 1] == direction
        x = sample[keep]
        marks = cases[keep]
        entries = marks[:, 0]
        n = len(CONDITIONS)
        for j in range(n):
            which = marks[:, j + 2] > 0
            again = marks[:, n + j + 2] > 0
            overlap = marks[:, 2 * n + j + 2] > 0
            v = x[which]
            total = v.sum(0)
            net = total[5]
            notional = total[6]
            count = len(np.unique(entries[which]))
            days = len(np.unique((entries[which] // 512) // 24))
            effects = x[again].sum(0)
            output.append(
                [
                    group,
                    y,
                    o,
                    model,
                    flag,
                    direction,
                    j,
                    CONDITIONS[j],
                    len(files),
                    *total,
                    count,
                    days,
                    net * 1.0e4 / notional if notional else None,
                    int((which & ~overlap).sum()),
                    effects[0],
                    effects[5],
                    effects[6],
                    effects[5] * 1e4 / effects[6] if effects[6] > 0 else None,
                ]
            )
    return output


def main(workers):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    stamp = time.time()
    d = read(INPUT / "summary.json")
    assert digest(INPUT / "index.csv") == d["files"]["index.csv"]
    f = tab(INPUT / "index.csv")
    for y, o in CASES:
        cached(y, o, d)
    jobs = []
    for (y, o, kind, model, wealth), data in f.groupby(["年", "递补", "类型", "方案", "复投"]):
        inputs = data[["原路径", "原摘要", "分解路径", "分解摘要"]].values.tolist()
        jobs.append((int(y), int(o), int(kind), str(model), int(wealth), inputs))
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(one, j) for j in jobs]):
            results.extend(future.result())
            if len(results) % 340 == 0:
                print(len(results), flush=True)
    assert len(jobs) == 160 and len(results) == len(jobs) * len(CONDITIONS) * 2
    assert sum(row[9] for row in results if row[6] == 0) == 10707205
    assert sum(row[10] for row in results if row[6] == 0) == 5591075
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / "context.csv"
    fields = "类型 年 递补 方案 复投 方向 信号 事项 路径 总减仓 亏损 盈利 负收益 正收益 净收益 执行本金 方向收益 选币收益 成本贡献 毛利转亏 累计秒数 含加仓 方向币种时点 自然日 净收益基点 最近加仓不符 最近加仓次数 最近加仓净收益 最近加仓本金 最近加仓收益基点".split()
    assert all(len(r) == len(fields) for r in results)
    write_csv(file, fields, sorted(results))
    frozen(
        DEST / "report.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            inputs=digest(INPUT / "summary.json"),
            table=digest(file),
            scopes=len(jobs),
            samples=len(results),
            seconds=time.time() - stamp,
        ),
    )
    print(len(results), time.time() - stamp)


if __name__ == "__main__":
    main(int(sys.argv[1]))
