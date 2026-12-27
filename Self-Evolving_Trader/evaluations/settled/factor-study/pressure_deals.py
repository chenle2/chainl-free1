from __future__ import annotations
from pathlib import Path
import time
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_audit import HOME, CASES, tab
from pressure_close_ledger import HEAD, COSTS, detailed
from pressure_inputs import load_data
from pressure_spreads import tables
from pressure_flow import settled
from pressure_engine import run_year
from pressure_family_inputs import DIR
from pressure_attribution import HOLDING

KEY = "7ef0f03a515ad799d47626269434e1f78d8fa875219f1a2a50e97e818ebdfbf7"
PLAN = HOME / "attribution-03.json"
OUT = HOME / "attribution-03"
POOL = {}
COLS = "近六小时涨幅 近一日涨幅 周涨幅 近三日小时波动 一日未平仓量变化 头部持仓比对数 头部账户比对数 全体账户比对数 合约主动量差一日 现货主动量差一日 永续指数价差 溢价指数 已支付资金费率一日 现货量三日对七日 BTC一日涨幅 一日上涨占比".split()


def factors(series, external, span):
    end = np.arange(168, span + 168)
    price = series[790 : 958 + span]
    premium, index, spot = [k[: 168 + span] for k in external]

    def diff(x, k):
        return x[end] - x[end - k]

    def total(x, h):
        on = np.isfinite(x)
        valid = diff(np.cumsum(on, 0), h) == h
        return np.where(valid, diff(np.cumsum(np.where(on, x, 0.0), 0), h), np.nan)

    def flow(x, buy):
        return total(2 * buy - x, 24) / np.maximum(total(x, 24), 1e-9)

    log = np.log(price[:, :, 3])
    gain = np.diff(log, axis=0, prepend=log[:1])
    turnover = spot[:, :, 4]
    return [np.expm1(diff(log, h)) for h in (6, 24, 168)] + [
        np.sqrt(np.maximum(0.0, total(gain**2, 72) / 72.0)),
        np.expm1(diff(price[:, :, 9], 24)),
        price[end, :, 12],
        price[end, :, 11],
        price[end, :, 13],
        flow(price[:, :, 4], price[:, :, 5]),
        flow(turnover, spot[:, :, 5]),
        np.expm1(np.log(price[end, :, 3] / index[end, :, 3])),
        premium[end, :, 3],
        total(price[:, :, 6] / price[:, :, 0], 24),
        total(turnover, 72) / np.maximum(total(turnover, 168) * (72 / 168), 1e-9),
    ]


def prepare(y, o):
    data = load_data(y, o, True)
    external = tables(data)
    details = []
    models = []
    for j, (a, b) in enumerate(data.spans):
        facts = factors(data.series[j], [q[j] for q in external], b - a)
        facts.extend([np.broadcast_to(data.inputs[a:b, [k]], (b - a, 20)) for k in (1, 7)])
        details.append(np.stack(facts, axis=2))
        models.append(settled(data.targets[a:b, 0], data.series[j]))
    fields = np.vstack(details)
    assert fields.shape == (len(data.clock), 20, len(COLS))
    POOL[y, o] = data, np.concatenate(models, axis=1)
    context = OUT / f"context-{y}-{o}.npz"
    np.savez_compressed(
        context, clock=data.clock, symbols=data.symbols[data.spans[:, 0]], spans=data.spans, state=fields
    )
    return context.name, digest(context)


def get_inputs(family, row, prepared):
    y, o, p, d, flag, name = row[:6]
    data, tables = POOL[y, o]
    if family == 1:
        threshold = [0.005, 0.02, 0.02, 0.01][int(name)]
        return tables[int(name)], np.arange(len(data.clock)) % 6 == p, threshold
    source, sha = prepared[y, o, name, flag, p]
    file = DIR / source
    assert digest(file) == sha
    with np.load(file, allow_pickle=False) as v:
        rows = v["rows"]
        orders = np.zeros((len(data.clock), 20))
        orders[rows] = v["w"]
    active = np.zeros(len(orders), dtype=bool)
    active[rows] = True
    return orders, active, 0.005


REFERENCES = {}


def replay(job):
    family, row = job
    y, o, phase, delay, invest, name, location, sha = row
    data, _ = POOL[y, o]
    owner = HOME / f"losses-{family:02d}"
    receipt = owner / location
    assert digest(receipt) == sha
    w, active, threshold = get_inputs(family, row, REFERENCES)
    settings = [10000.0, 10000.0, invest, 7.5, 2.0, 4.0, 0.05, threshold]
    _, net, _, tape = run_year(data, w, active, delay, settings, True)
    with np.load(receipt, allow_pickle=False) as src:
        recorded = src["exits"]
        history = src["hourly"]
    np.testing.assert_allclose(history[:, 1], net, rtol=0.0, atol=1.0e-6)
    current = detailed(data, tape, recorded)
    path = OUT / f"ledger-{family}" / Path(location).relative_to("ledger")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, attribution=current)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["attribution"], current)
    losing = recorded[:, 11] < -1.0e-9
    losing_side = current[losing]
    modes = np.bincount(losing_side[:, 7].astype(int), minlength=len(COSTS))
    assert int(losing.sum()) == modes.sum()
    net_value = current[:, :7].sum()
    assert abs(net.sum() - net_value) < 1e-6
    idx = [family, y, o, phase, delay, invest, name, location, sha, str(path.relative_to(OUT)), digest(path)]
    summary = [
        family,
        y,
        o,
        phase,
        delay,
        invest,
        name,
        len(current),
        int(losing.sum()),
        int(((recorded[:, 7] >= 0) & losing).sum()),
        net.sum(),
        recorded[losing, 11].sum(),
        float(np.max(abs(recorded[:, 11] - current[:, :7].sum(1)), initial=0.0)),
        *modes,
        *losing_side[:, :7].sum(0),
    ]
    return idx, summary


def group(rows):
    return [replay(x) for x in rows]


def all_samples(workers):
    start = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    assert 0 <= workers <= 30
    assert not (OUT / "summary.json").exists()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = tab(DIR / "index.csv")
    for r in sources.itertuples():
        REFERENCES[r.年, r.递补, r.策略, r.复投, r.起点] = (r.文件, r.摘要)
    tasks = []
    for family in (1, 2):
        src = HOME / f"losses-{family:02d}"
        assert digest(src / "index.csv") == read(src / "report.json")["files"]["index.csv"]
        for q in tab(src / "index.csv").itertuples():
            name = q.版本 if family == 1 else q.策略
            phase = q.起点 if family == 1 else q.启动
            tasks.append((family, (q.年, q.递补, phase, q.延迟, q.复投, name, q.路径, q.摘要)))
    assert len(tasks) == 2580
    files = dict([prepare(*CASES[0])])
    test = replay(next(x for x in tasks if x[1][0] == 2023))
    print("样本", test[1][:13], flush=True)
    if not workers:
        return
    for k in CASES[1:]:
        files.update([prepare(*k)])
    index = []
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        jobs = [pool.submit(group, tasks[i : i + 8]) for i in range(0, len(tasks), 8)]
        for f in as_completed(jobs):
            for record, summary in f.result():
                index.append(record)
                rows.append(summary)
            if len(rows) % 120 == 0:
                print(len(rows), flush=True)
    assert len(rows) == 2580 and sum(q[7] for q in rows) == 10707205 and sum(q[8] for q in rows) == 5591075
    prefix = "类型 年 递补 起点 延迟 复投 方案 "
    for tag, cols, items in [
        ("index", "原路径 原摘要 分解路径 分解摘要", index),
        (
            "losses",
            "总平仓数 亏损平仓 毛利非负转亏 净收益 负收益 最大明细误差 "
            + " ".join(COSTS)
            + " "
            + " ".join(k + "贡献" for k in COSTS),
            rows,
        ),
    ]:
        f = OUT / f"{tag}.csv"
        header = (prefix + cols).split()
        assert all(len(v) == len(header) for v in items)
        write_csv(f, header, sorted(items))
        files[f.name] = digest(f)
    frozen(
        OUT / "summary.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            core=digest(Path(__file__).with_name("pressure_close_ledger.py")),
            closed=HOLDING,
            columns=HEAD,
            states=COLS,
            components=COSTS,
            files=files,
            ledgers=len(rows),
            time=time.time() - start,
        ),
    )
    print("复核", len(rows), sum(q[7] for q in rows), sum(q[8] for q in rows), max(q[12] for q in rows))


if __name__ == "__main__":
    all_samples(int(sys.argv[1]))
