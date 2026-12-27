from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, tab
from pressure_flow_gate import signal, CACHED, LIMIT
from pressure_liquid_engine import run_year, FailedFill

KEY = "f259b4ca1eda46e41cd2be7f030b71ae15c3b1c2b76f20de99ebb5a80ae28df2"
PLAN = HOME / "liquid-29.json"
SPEC = read(PLAN)["design"]
OUT = HOME / "liquid-29"
PREV = HOME / "capacity-28"
STUDY = {}
SCENARIOS = SPEC["候选"]
ORIGINAL = {}


def earlier(task):
    y, o, lag, portion = task
    file = OUT / "volume" / f"{y}-{o}-{lag}-{int(1000 * portion)}.npy"
    source = STUDY[y, o][0]
    levels = np.zeros((9, len(source.clock), 20, 2), dtype=float)
    for ix, (a, b) in enumerate(source.spans):
        lots = source.lot[ix, 0]
        start = b - 168
        offset = lag // 60
        series = source.minute[start - 169 : b - 2, :, offset : offset + 15, 1:3]
        assert len(series) == 335
        shares = np.floor(series * portion / lots[None, :, None, None] + 1.0e-9) * lots[None, :, None, None]
        totals = shares.sum(axis=2)
        for j, window in enumerate((48, 96, 168)):
            order = np.lib.stride_tricks.sliding_window_view(totals[-167 - window :], window, axis=0)
            assert order.shape == (168, 20, 2, window)
            np.testing.assert_array_equal(order[:, :, :, -1], totals[-168:])
            bound = np.quantile(order, [0.1, 0.25, 0.5], axis=-1)
            levels[3 * j : 3 * (j + 1), start:b] = bound
    np.save(file, levels)
    return file.name, digest(file)


def make_inputs(n):
    (OUT / "volume").mkdir(exist_ok=True, parents=True)
    marker = OUT / "volume/index.json"
    if not marker.exists():
        jobs = [(y, o, lag, portion) for y, o in CASES for lag in (180, 600) for portion in SPEC["参与率"]]
        with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
            rows = dict(pool.map(earlier, jobs))
        frozen(marker, dict(code=digest(Path(__file__)), files=rows))
    audit = read(marker)
    assert audit["code"] == digest(Path(__file__))
    for k, v in audit["files"].items():
        assert digest(OUT / "volume" / k) == v
    for y, o in CASES:
        for lag in (180, 600):
            for f in SPEC["参与率"]:
                path = OUT / "volume" / f"{y}-{o}-{lag}-{int(f * 1000)}.npy"
                ORIGINAL[y, o, lag, f] = np.load(path, mmap_mode="r", allow_pickle=False)


def experiment(task):
    profile, lag, phase, rate = task
    family = SCENARIOS[profile]
    summary = []
    failure = []
    calendars = []
    detail = []
    for rule, name in enumerate(SPEC["名称"]):
        if rule < 4:
            early = (6, 24, 48, 72)[rule]
            mode = -1
            idx = 0
        else:
            idx = (rule - 4) // 2
            look, quantile, early = SPEC["参数"][rule - 4]
            assert (48, 96, 168)[idx // 3] == look and (0.1, 0.25, 0.5)[idx % 3] == quantile
            mode = 1
        initial = 10000.0
        posts = []
        prior = None
        prefix = [family, rate, phase, lag, rule, name]
        for y, o in CASES:
            if y == 2026 and not o:
                prior = initial
            if o:
                initial = prior
            if initial is None:
                failure.append([*prefix, y, o, "前期未完成"])
                continue
            src, weights = STUDY[y, o]
            capacity = ORIGINAL[y, o, lag, rate][idx]
            args = [initial, 10000.0, 1.0, 7.5, 2.0, 4.0, rate, LIMIT[family]]
            try:
                output, curve, _, _ = run_year(
                    src,
                    weights[profile],
                    np.arange(len(src.clock)) % 6 == phase,
                    lag,
                    args,
                    False,
                    mode,
                    early,
                    capacity,
                )
            except FailedFill as err:
                failure.append([*prefix, y, o, str(err)])
                initial = None
                continue
            detail.append([*prefix, y, o, initial, initial + output[1], *output[:16]])
            initial += output[1]
            if y < 2026:
                posts.append((curve, output))
                continue
            chunks = [*posts, (curve, output)]
            sequence = np.concatenate([c for c, r in chunks])
            day = sequence.reshape(-1, 24).sum(1)
            account = 10000.0 + np.r_[0.0, sequence.cumsum()]
            assert len(sequence) == 34896 and abs(account[-1] - initial) < 1e-5
            dd = 100.0 * np.max(1.0 - account / np.maximum.accumulate(account))
            compound = 1.0e4 * np.log(initial / 10000.0) / len(sequence)
            summary.append(
                [
                    *prefix,
                    o,
                    initial,
                    sequence.mean(),
                    dd,
                    day.min(),
                    sequence.min(),
                    100.0 * min(day / account[:-1:24]),
                    100.0 * min(sequence / account[:-1]),
                    compound,
                    sum(s[9] * len(c) for c, s in chunks) / 34896.0,
                    *[sum(s[j] for c, s in chunks) for j in (7, 8, 10, 11, 12)],
                ]
            )
            calendars.append(day)
    return summary, failure, detail, calendars


def main(n):
    assert digest(PLAN) == KEY and all(digest(Path(s)) == v for s, v in read(PLAN)["inputs"].items())
    start = time.time()
    for key in CASES:
        signal(key)
        src, weights, _ = CACHED.pop(key)
        STUDY[key] = src, weights[SCENARIOS].copy()
    make_inputs(min(n, 12))
    print("预备", time.time() - start, flush=True)
    jobs = [
        (i, lag, p, fraction)
        for fraction in SPEC["参与率"]
        for i in range(len(SCENARIOS))
        for p in range(6)
        for lag in (180, 600)
    ]
    cache = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        poolset = {pool.submit(experiment, q): q for q in jobs}
        for f in as_completed(poolset):
            cache[poolset[f]] = f.result()
            if len(cache) % 12 == 0:
                print(len(cache), flush=True)
    allrows, failed, annual, data = ([r for q in jobs for r in cache[q][n]] for n in range(4))
    assert len(annual) + len(failed) == len(jobs) * 5 * len(SPEC["名称"])
    fields = {}
    common = "方案 参与率 起点 延迟 版本 方法 "
    for label, head, rows in [
        (
            "paths",
            "递补 期末 每小时 最大回撤 最差日 最差小时 日跌幅 小时跌幅 几何基点 平均持仓 交易成本 资金费 成交数 部分 未成交",
            allrows,
        ),
        ("invalid", "年 递补 原因", failed),
        (
            "annual",
            "年 递补 期初 期末 小时 净收益 每小时 最大回撤 最差小时 最差日 调仓金额 交易成本 资金费 平均持仓 成交数 部分 未成交 未成交额 最高敞口比 超额小时",
            annual,
        ),
    ]:
        f = OUT / (label + ".csv")
        names = (common + head).split()
        assert all(len(r) == len(names) for r in rows)
        write_csv(f, names, rows)
        fields[f.name] = digest(f)
    f = OUT / "daily.npz"
    np.savez_compressed(f, days=np.stack(data))
    fields[f.name] = digest(f)
    ref = tab(PREV / "annual.csv")
    now = tab(OUT / "annual.csv")
    old = ref[(ref.资金上限 == 0) & (ref.提前小时.isin([6, 24, 48, 72]))]
    now = now[now.版本 < 4].copy()
    now["提前小时"] = now.版本.map({0: 6, 1: 24, 2: 48, 3: 72})
    idx = "方案 参与率 起点 延迟 年 递补 提前小时".split()
    left = old.set_index(idx).sort_index()
    right = now.set_index(idx).sort_index()
    assert left.index.equals(right.index)
    for k in ("期末", "净收益", "交易成本", "成交数", "最大回撤"):
        np.testing.assert_allclose(left[k], right[k], rtol=0.0, atol=1.0e-6)
    frozen(
        OUT / "report.json",
        dict(
            source=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_liquid_engine.py")),
            plan=KEY,
            previous=digest(PREV / "proof.json"),
            files=fields,
            valid=len(annual),
            failed=len(failed),
            checked=len(now),
            paths=len(allrows),
            elapsed=time.time() - start,
        ),
    )
    print("复核", len(now), "年度", len(annual), len(failed), "持续", len(allrows), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
