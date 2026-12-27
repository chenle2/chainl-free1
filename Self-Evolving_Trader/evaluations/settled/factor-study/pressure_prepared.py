from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from pressure_audit import HOME, CASES, tab
from pressure_bounded_engine import run_year

PLAN = HOME / "prepared-56.json"
KEY = "38a9d9ec7dab5e224d62e3d6d5afe8b1b506961bf2bee9258979c03540d01a69"
SOURCE = HOME / "tail-budget-51"
DIR = HOME / "prepared-56"
DESIGN = read(PLAN)["design"]
RULES = read(HOME / "tail-budget-51.json")["design"]
MARKETS = [(2022, 0), *CASES]
STORAGE = {}
RAW = {}
PARAMS = {
    0: (6, 0.005),
    2: (6, 0.02),
    26: (6, 0.01),
    27: (6, 0.02),
    36: (2, 0.01),
    47: (6, 0.02),
    56: (2, 0.01),
}
TAGS = "clock spans symbols hour minute exit lot".split()


def from_inputs(module):
    table = {}
    for y, o in MARKETS:
        if y == 2022:
            view = module.FEEDS[min(module.FEEDS)]
            weights = {k: module.TRIAL[0, k] for k in PARAMS}
            times = {k: v.hour for k, v in module.FEEDS.items()}
        else:
            view = module.GOALS[y, o][0]
            weights = {k: module.CACHED[y, o][1][k] for k in PARAMS}
            times = {0.0: view.hour}
        depth = {}
        for delay in (180, 600):
            for rate in DESIGN["参与率"]:
                if y == 2022:
                    value = module.BANK[delay, rate]
                else:
                    value = module.ORIGINAL[y, o, delay, rate][7]
                depth[delay, rate] = value
        table[y, o] = (view, weights, times, depth, module.DRAWDOWN[y, o])
    assert module.SCHEDULE == PARAMS
    return table


def pack(base, year, alternate, config):
    data, weights, clocks, depth, alarms = config
    key = f"{year}-{alternate}"
    directory = base / key
    directory.mkdir(exist_ok=True, parents=True)
    arrays = {k: getattr(data, k) for k in TAGS}
    layouts = {}
    for value, frame in clocks.items():
        token = "hour"
        if not np.array_equal(frame, data.hour):
            token = "hour-" + str(value)
            arrays[token] = frame
        layouts[str(value)] = token
    for label, item in weights.items():
        arrays[f"weights-{label}"] = item
    for (lag, rate), item in depth.items():
        arrays[f"volume-{lag}-{int(1000 * rate)}"] = item
    for code in range(len(alarms)):
        group = next((x for x in range(code) if np.array_equal(alarms[x], alarms[code])), code)
        arrays[f"alarms-{group}"] = alarms[code]
        layouts["risk-" + str(code)] = f"alarms-{group}"
    rows = {}
    for name, value in arrays.items():
        assert not value.dtype.hasobject
        path = directory / (name + ".npy")
        if not path.exists():
            np.save(path, value, allow_pickle=False)
        old = np.load(path, mmap_mode="r", allow_pickle=False)
        assert value.dtype == old.dtype and np.array_equal(value, old)
        rows[name] = dict(
            shape=list(value.shape), dtype=value.dtype.str, digest=digest(path), bytes=path.stat().st_size
        )
    return key, dict(arrays=rows, layout=layouts)


def unpack(job):
    key, meta = job
    arrays = {}
    y, o = key
    for name, ref in meta["arrays"].items():
        target = DIR / f"{y}-{o}" / (name + ".npy")
        assert target.stat().st_size == ref["bytes"] and digest(target) == ref["digest"]
        raw = np.load(target, mmap_mode="r", allow_pickle=False)
        assert list(raw.shape) == ref["shape"] and raw.dtype.str == ref["dtype"] and not raw.flags.writeable
        arrays[name] = raw
    src = SimpleNamespace(**{n: arrays[n] for n in TAGS})
    assert np.all(np.diff(src.clock) == 3600) and src.hour.shape == (len(src.clock), 20, 7)
    assert len(src.spans) == 12 and src.spans[0, 0] == 0 and src.spans[-1, 1] == len(src.clock)
    times = {float(k): arrays[name] for k, name in meta["layout"].items() if not k.startswith("risk-")}
    alarms = {i: arrays[meta["layout"]["risk-" + str(i)]] for i in range(len(RULES["规则"]))}
    weights = {k: arrays[f"weights-{k}"] for k in PARAMS}
    depth = {
        (lag, rate): arrays[f"volume-{lag}-{int(rate * 1000)}"]
        for lag in (180, 600)
        for rate in DESIGN["参与率"]
    }
    return key, (src, weights, times, depth, alarms)


def check():
    assert digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    assert digest(SOURCE / "annual.csv") == read(SOURCE / "proof.json")["files"]["annual.csv"]


def load_cache():
    check()
    receipt = read(DIR / "manifest.json")
    assert receipt["source"] == digest(Path(__file__)) and receipt["plan"] == KEY
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [((y, o), receipt["contents"][f"{y}-{o}"]) for y, o in MARKETS]
        out = dict(pool.map(unpack, jobs))
    return out


def view_at(key, price):
    base, _, settle, _, _ = STORAGE[key]
    return SimpleNamespace(**dict(vars(base), hour=settle[price]))


def execute(job):
    model, p, d, flag, fraction, cost, action, y, o, mark, initial, final, trades, charge, funding = job
    key = y, o
    src = view_at(key, mark)
    _, w, _, depth, alarms = STORAGE[key]
    _, mode, _, _, budget = RULES["规则"][action]
    stride, threshold = PARAMS[model]
    cfg = [initial, 10000.0, flag, *RULES["费用"][cost], 4.0, fraction, threshold]
    stats, net, _, _, _ = run_year(
        src,
        w[model],
        np.arange(len(src.clock)) % stride == p,
        d,
        cfg,
        False,
        1,
        2,
        depth[d, fraction],
        alarms[action],
        mode,
        budget,
    )
    diff = np.abs(
        np.subtract([net.sum() + initial, stats[10], stats[7], stats[8]], [final, trades, charge, funding])
    )
    assert max(diff) < 1.0e-5
    return net, diff


def run(job):
    identity = tuple(job[:10])
    net, diff = execute(job)
    if identity in RAW:
        err = abs(net - RAW[identity]).max()
        assert np.array_equal(net, RAW[identity])
        return [*identity, len(net), err, *diff], None
    return [*identity, len(net), 0.0, *diff], net


def batch(jobs, workers):
    started = time.time()
    run(jobs[0])
    compiled = time.time() - started
    headers = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for job, (row, hours) in zip(jobs, pool.map(run, jobs, chunksize=8), strict=True):
            headers.append(row)
            if hours is not None:
                RAW[tuple(job[:10])] = hours
    return headers, compiled, time.time() - started - compiled


def main(n):
    import pressure_rebound_budget as registry

    begin = time.time()
    check()
    header = tab(SOURCE / "annual.csv")
    chosen = header[header.方案.isin(DESIGN["方案"]) & header.措施.isin(DESIGN["措施"])]
    jobs = [
        (
            r.方案,
            r.相位,
            r.延迟,
            r.复投,
            r.参与率,
            r.高成本,
            r.措施,
            r.年,
            r.递补,
            r.终止价,
            r.期初,
            r.期末,
            r.成交数,
            r.交易成本,
            r.资金费,
        )
        for r in chosen.itertuples()
    ]
    assert len(jobs) == 2560 and not RAW
    load_begin = time.time()
    registry.setup()
    STORAGE.update(from_inputs(registry))
    original = time.time() - load_begin
    _, cost1, run1 = batch(jobs, n)
    stamp = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(pack, DIR, y, o, STORAGE[y, o]) for y, o in MARKETS]
        contents = dict(f.result() for f in tasks)
    frozen(DIR / "manifest.json", dict(plan=KEY, source=digest(Path(__file__)), contents=contents))
    built = time.time() - stamp
    STORAGE.clear()
    cut = time.time()
    STORAGE.update(load_cache())
    mapped = time.time() - cut
    rows, cost2, run2 = batch(jobs, n)
    table = DIR / "check.csv"
    write_csv(
        table,
        "方案 起点 延迟 复投 参与率 高成本 措施 年 递补 终止价 小时 逐时差 期末差 成交数差 交易支出差 资金费差".split(),
        rows,
    )
    stats = dict(
        before=original,
        compute1=run1,
        compile1=cost1,
        build=built,
        prepared=mapped,
        compute2=run2,
        compile2=cost2,
        whole=time.time() - begin,
    )
    frozen(
        DIR / "proof.json",
        dict(
            config=KEY,
            source=digest(Path(__file__)),
            inputs=digest(DIR / "manifest.json"),
            table=digest(table),
            times=stats,
        ),
    )
    print("检查记录", len(rows), sum(x[10] for x in rows), max(q[11] for q in rows))
    print(stats)


if __name__ == "__main__":
    main(int(sys.argv[1]))
