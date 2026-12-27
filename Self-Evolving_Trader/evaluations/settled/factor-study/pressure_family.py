from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.net_rate import factors
from sim.regime_observation import digest
from family_review import validated
from family_benchmark import approved, build, data
from family_coverage import tape, schedule, participant
from pressure_audit import HOME, CASES
from pressure_engine import run_year
from pressure_inputs import load_data
from pressure_losses import TABLE, PIVOT, VALUE, summarize_one
from pressure_attribution import PARTS, review

PLAN = HOME / "losses-02.json"
DEST = HOME / "losses-02"
KEY = "585945456ad112e4ebeef7ff6a86ae5d9b3282e0c416bdb6510fbff062cc74fd"
STORE = {}
HEADER = "年 递补 类型 启动 延迟 复投 策略 周期"


def inputs(y, o):
    market = load_data(y, o, True)
    ref = {}
    jobs = []
    proof = {}
    for family in ("pressure", "direct", "slow"):
        a, _, net, bad, source = validated(y, o, family)
        assert len(bad) == 0
        proof[family] = source
        for idx, row in a[a.费用 == "pressure"].iterrows():
            ident = family, row.策略, int(row.启动), int(row.延迟秒), int(row.复投)
            ref[ident] = (net[idx].copy(), row.成交笔数, row.综合交易成本)
        for k in range(6):
            jobs.append((y, o, family, k))
    assert len(ref) == 420
    _, _, monthly, _, _, _, signals = data(y, bool(o))
    all_series = [(*row[:-1], factors(row[2].panel)) for row in tape(y, o, True)[0]]
    STORE[y, o] = (market, ref, monthly, signals, all_series, proof)
    return jobs


def specification(src, monthly, signals, all_series, group, number):
    out = {}
    if group == "pressure":
        original = approved()
        ready = build(monthly, signals, original, number)
        for name in ready:
            marker = "ridge-short" if name == "growth-short" else name
            weights = np.zeros((len(src.clock), 20))
            for a, b in src.spans:
                symbols, table, step = ready[marker][int(src.clock[a])]
                assert np.array_equal(symbols, src.symbols[a]) and step == 6
                weights[a:b] = table[958 : 958 + b - a]
            active = np.arange(len(weights)) % 6 == number
            out[name, number] = weights, active, 6
        out["growth-short", number] = out["ridge-short", number]
        return out
    names = (
        ["rate"]
        if group == "slow"
        else [
            "positions-6h",
            "positions-12h",
            "positions-24h",
            "global-accounts",
            "global-accounts-buffer",
            "relative-ratio-buffer",
        ]
    )
    for name in names:
        cfg = participant(name)
        spacing = cfg["spec"]["members"][0]["stride"]
        for phase in range(number, spacing, 6):
            target = np.zeros((len(src.clock), 20))
            active = np.zeros(len(src.clock), dtype=bool)
            for (left, right), (start, end, v, n, x, y, terms) in zip(src.spans, all_series, strict=True):
                assert start == src.clock[left] and end == src.clock[right - 1] + 3600
                w, on, skipped = schedule(v, n, x, y, terms, phase, name, cfg)
                assert len(skipped) + on.sum() == len(range(phase, len(on), spacing))
                target[left:right][on] = w[958 : 958 + right - left][on]
                active[left:right] = on
            out[name, phase] = target, active, spacing
    return out


def run(job):
    y, o, group, k = job
    src, ref, monthly, signals, series, info = STORE[y, o]
    choices = specification(src, monthly, signals, series, group, k)
    frames = {label: [] for label in TABLE}
    index = []
    audit = []
    for ident, (expected, ntrades, costs) in ref.items():
        role, name, phase, lag, invest = ident
        if role != group or phase % 6 != k:
            continue
        w, on, spacing = choices[name, phase]
        settings = [10000.0, 10000.0, invest, 7.5, 2.0, 4.0, 0.05, 0.005]
        metrics, net, _, detail = run_year(src, w, on, lag, settings, True)
        err = abs(net - expected).max()
        diff = abs(costs - metrics[7])
        if err > 1.0e-6 or diff > 1.0e-6 or metrics[10] != ntrades:
            raise ValueError((job, ident, err, diff, metrics[10], ntrades))
        values = review(src, detail, phase, spacing, (2.0, 7.5))
        prefix = [y, o, group, phase, lag, invest, name, spacing]
        np.testing.assert_allclose(values["hourly"][:, 1], expected, rtol=0, atol=1.0e-6)
        audit.append(
            [
                *prefix,
                len(net),
                int(ntrades),
                int(on.sum()),
                int(len(range(phase, len(net), spacing)) - on.sum()),
                err,
                diff,
                abs(values["exits"][:, 11].sum() - expected.sum()),
                info[role],
            ]
        )
        other = ref[group, name, phase, 780 - lag, invest][0]
        records = {}
        for level, ledger in values.items():
            first = VALUE[level]
            cols = summarize_one(level, ledger, first)
            if level == "exits":
                records[level] = ledger
            else:
                if level == "hourly":
                    late = other
                else:
                    a, b = ledger[:, 2:4].astype(int).T
                    diffable = np.r_[0.0, other.cumsum()]
                    late = diffable[b] - diffable[a]
                loss = ledger[:, first] < -1.0e-9
                cols.extend([int((late[loss] >= 0).sum()), (late[loss] - ledger[loss, first]).sum()])
                records[level] = np.column_stack([ledger, late])
                assert np.all(ledger[loss, PIVOT[level]] >= 0)
            frames[level].append([*prefix, *cols])
        folder = DEST / "ledger" / f"{y}-{o}-{group}"
        folder.mkdir(exist_ok=True, parents=True)
        file = folder / f"{phase}-{lag}-{name}-{invest}.npz"
        np.savez_compressed(file, **records, symbols=src.symbols[src.spans[:, 0]], spans=src.spans, active=on)
        with np.load(file, allow_pickle=False) as trial:
            for level in TABLE:
                np.testing.assert_array_equal(trial[level], records[level])
        index.append([*prefix, str(file.relative_to(DEST)), digest(file)])
    assert len(index) == {"pressure": 34, "direct": 20, "slow": 16}[group]
    return frames, index, audit


def main(workers):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    started = time.time()
    jobs = []
    for key in CASES:
        jobs.extend(inputs(*key))
        print("行情", key, flush=True)
    if workers == 0:
        for k in (0, 6, 12):
            print("试算", jobs[k], len(run(jobs[k])[1]), flush=True)
        return
    frames = {n: [] for n in TABLE}
    orders = []
    audit = []
    assert 1 <= workers <= 32
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for item in as_completed([pool.submit(run, j) for j in jobs]):
            result, files, events = item.result()
            for name, rows in result.items():
                frames[name].extend(rows)
            orders.extend(files)
            audit.extend(events)
            print("已完成", len(orders), flush=True)
    assert len(orders) == len(audit) == 2100
    names = {(r[6], r[5]) for r in audit}
    assert len(names) == 24
    weights = {}
    stored = {}
    for t, group in frames.items():
        title = "数量 亏损数量 盈利数量 全部净收益 亏损合计 单次最低 毛利非负转亏"
        title += (
            " 亏损多头 亏损空头" if t == "exits" else " " + " ".join(PARTS) + " 另一延迟不亏 另一延迟减现值"
        )
        weights[t] = [sum(int(r[i]) for r in group) for i in (8, 9, 10, 14)]
        stored[t] = title, group
    stored["checks"] = "小时 成交数 信号数 暂缓 逐时损益偏差 成本偏差 平仓归集偏差 原始凭据", audit
    stored["index"] = "路径 摘要", orders
    files = {}
    for title, (cols, items) in stored.items():
        f = DEST / (title + ".csv")
        fields = (HEADER + " " + cols).split()
        assert all(len(r) == len(fields) for r in items)
        write_csv(f, fields, sorted(items))
        files[f.name] = digest(f)
    frozen(
        DEST / "report.json",
        dict(
            locked=KEY,
            engine=digest(Path(__file__)),
            files=files,
            versions=len(names),
            annual=len(orders),
            count=weights,
            headers={k: v + ([] if k == "exits" else ["另一延迟"]) for k, v in TABLE.items()},
            parts=PARTS,
            elapsed=time.time() - started,
        ),
    )
    print("全量验证", len(orders), len(names), weights)


if __name__ == "__main__":
    main(int(sys.argv[1]))
