from __future__ import annotations
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from pressure_audit import HOME, tab
from pressure_deadline_select import setup, playback, DEST as ORIGINAL
from pressure_reset_wealth import MARK, SAMPLES
from pressure_prepared import STORAGE
from pressure_mark_observed import margin_path
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from normalized_2022 import EVENT

PLAN = HOME / "risk-marks-76.json"
KEY = "a71f9517f8f252f4b0be27698f15ab6730066406e4c510c9326b87cf673a3643"
SPEC = read(PLAN)["design"]
INPUT = HOME / "marks-75/ordered"
DEST = HOME / "risk-marks-76"
PRICES = {}
REFERENCE = {}
LEVELS = np.asarray(SPEC["缓冲"], dtype=float)


def load():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    proof = read(INPUT / "proof.json")
    patch = INPUT.parent / "patched"
    amendment = read(patch / "proof.json")
    assert amendment["source"] == digest(INPUT / "proof.json")
    assert amendment["extra"] == digest(INPUT.parent / "gaps/proof.json")
    assert amendment["program"] == digest(Path(__file__).with_name("pressure_mark_merge.py"))
    assert all(digest(patch / k) == v for k, v in amendment["files"].items())
    assert proof["archives"] == digest(INPUT.parent / "sources.json")
    assert proof["source"] == digest(Path(__file__).with_name("pressure_align_mark.py"))
    assert digest(ORIGINAL / "annual.csv") == read(ORIGINAL / "proof.json")["files"]["annual.csv"]
    sample = tab(ORIGINAL / "annual.csv")
    selected = sample[sample.方法.isin(SPEC["退出"]) & sample.方案.isin(SPEC["方案"])]
    for r in selected.itertuples():
        assert r.状态 == 0
        marker = (r.模型, r.方案, r.相位, r.延迟, r.复投, r.方法, r.年, r.递补)
        REFERENCE[marker] = r.期初, r.期末, r.执行支出, r.资金费
    assert len(REFERENCE) == 384
    setup()
    for y, o in SAMPLES:
        src = STORAGE[y, o][0]
        points = np.full((len(src.clock), 60, 20, 4), np.nan)
        for i, (a, b) in enumerate(src.spans):
            file = INPUT / f"{y}-{o}-{i}.npy"
            assert digest(file) == proof["files"][file.name]
            if file.name in amendment["patches"]:
                file = patch / file.name
                assert digest(file) == amendment["patches"][file.name]
            points[a:b] = np.load(file, mmap_mode="r", allow_pickle=False)
        PRICES[y, o] = points
    print("资料准备完成", len(REFERENCE), flush=True)


def adverse(job):
    model, method, phase, delay, flag, rule, y, o = job
    start, end, expense, carry = REFERENCE[job]
    query = model, method, phase, delay, flag, y, o
    src, results = playback(query, -1, start, 0.01, 0, rule, True)
    status, _, _, net, _, _, stats, ledger = results
    assert not status
    np.testing.assert_allclose(
        [start + net.sum(), stats[1], stats[2]], [end, expense, carry], atol=1.0e-5, rtol=0.0
    )
    initial = int(src.clock[0])
    cutoff = (EVENT - initial) // 3600 if y == 2022 else -1
    stamp = int(EVENT % 3600 // 60)
    realized, record, verification = margin_path(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        net,
        ledger,
        MARK[y, o],
        delay // 60,
        0.01,
        flag,
        start,
        10000.0,
        PRICES[y, o],
        LEVELS,
        cutoff,
        stamp,
    )
    np.testing.assert_allclose(realized[59::60], start + net.cumsum(), atol=1.0e-5, rtol=0.0)
    month_end = src.spans[:, 1] * 60 - 1
    np.testing.assert_allclose(record[month_end, 1], realized[month_end], atol=1.0e-5, rtol=0.0)
    np.testing.assert_allclose(record[month_end, 0], realized[month_end], atol=1.0e-5, rtol=0.0)
    missing = ~np.isfinite(record[:, 0])
    assert not np.isinf(record).any() and np.isfinite(record[~missing]).all()
    assert np.isnan(record[missing]).all()
    missing_ticks = ~np.isfinite(PRICES[y, o][:, :, :, 3]).all(2).ravel()
    assert not np.any(missing & ~missing_ticks)
    equity = record[:, 0]
    free = record[:, 1]
    gross = record[:, 2]
    stress = record[:, 3]
    assert np.nanmin(equity - free) > -1.0e-5 and np.nanmax(stress - equity) < 1.0e-5
    assert np.nanmax(np.diff(record[:, 3:], axis=1)) < 1.0e-5
    assert np.nanmin(gross) > -1.0e-6
    nav = np.r_[start, free]
    transaction = np.r_[start, realized]
    compare = nav[60:] / nav[:-60] - 1.0
    observed = transaction[60:] / transaction[:-60] - 1.0
    j = int(np.nanargmin(compare))
    k = int(np.nanargmin(stress))
    x = int(np.nanargmax(1.0 - nav / np.fmax.accumulate(nav)))
    diff = (realized - free) / np.maximum(np.abs(free), 1.0)
    valid = gross > 1.0e-7
    relative = np.divide(gross, equity, out=np.zeros_like(gross), where=equity > 0.0)
    actual = initial + np.arange(len(realized)) * 60
    maximum = int(relative.argmax())
    costs = []
    for i, buffer in enumerate(LEVELS):
        margins = record[:, 4 + i]
        stable = equity - gross * buffer
        costs.append(
            [
                *job,
                buffer,
                np.nanmin(stable),
                np.nanmin(margins),
                int(actual[np.nanargmin(margins)]),
                int((stable <= 0).sum()),
                int((margins <= 0).sum()),
            ]
        )
    peaks = [
        *job,
        start,
        end,
        len(src.clock),
        int(valid.sum()),
        np.nanmin(equity),
        np.nanmin(free),
        np.nanmin(stress),
        int(actual[k]),
        float(100.0 * np.nanmax(1.0 - nav / np.fmax.accumulate(nav))),
        int(initial + x * 60),
        100.0 * compare[j],
        initial + j * 60,
        100.0 * observed.min(),
        initial + int(observed.argmin()) * 60,
        100.0 * np.nanmin(np.diff(nav) / nav[:-1]),
        100.0 * np.nanmax(abs(diff)),
        float(relative[maximum]),
        int(actual[maximum]),
        int((equity <= 0).sum()),
        int((stress <= 0).sum()),
        float(np.max(verification[2:])),
        int(missing.sum()),
        int(np.isnan(compare).sum()),
    ]
    edge = np.column_stack((realized, free, equity, gross, stress))
    window = np.column_stack([actual[j : j + 60], edge[j : j + 60]])
    assert len(window) == 60
    return (
        peaks,
        costs,
        np.vstack((edge[:60], edge[-60:])),
        window,
        (float(np.nanmin(nav)), float(np.nanmax(nav))),
    )


def joined(key, results):
    model, method, phase, delay, flag, rule = key
    combined = []
    for pool in ("早期", "原名单", "末年替换"):
        if pool == "早期":
            calendar = [(2022, 0)]
        else:
            calendar = [(2023, 0), (2024, 0), (2025, 0), (2026, int(pool == "末年替换"))]
        peak = 10000.0
        carry = 10000.0
        dd = 0.0
        trough = 0.0
        spent = 0.0
        overall = 0.0
        worst_trade = 0.0
        finish = 0
        min_equity = float("inf")
        min_stress = float("inf")
        stress_margin = float("inf")
        maximum = 0.0
        previous = None
        for y, o in calendar:
            ident = (*key, y, o)
            base, checks, edge, _, limits = results[ident]
            assert abs(carry - base[8]) < 1.0e-5
            carry = base[9]
            spent += base[10]
            min_equity = min(min_equity, base[12])
            min_stress = min(min_stress, base[14])
            stress_margin = min(stress_margin, checks[-1][10])
            maximum = max(maximum, base[24])
            dd = max(dd, base[16], 100.0 * (1.0 - limits[0] / peak))
            peak = max(peak, limits[1])
            if previous is not None:
                assert np.isfinite(edge[:60, :2]).all() and np.isfinite(previous).all()
                gap = 100.0 * (edge[:60, :2] / previous - 1.0)
                worst_trade = min(worst_trade, gap[:, 0].min())
                if np.min(gap[:, 1]) < trough:
                    trough = float(np.min(gap[:, 1]))
                    finish = int(STORAGE[y, o][0].clock[0] + (np.argmin(gap[:, 1]) + 1) * 60)
            previous = edge[-60:, :2]
            worst_trade = min(worst_trade, base[20])
            if base[18] < trough:
                trough = base[18]
                finish = base[19] + 3600
            overall = min(overall, base[22])
        combined.append(
            [
                *key,
                pool,
                int(spent),
                carry,
                (carry - 10000.0) / spent,
                dd,
                trough,
                finish,
                worst_trade,
                overall,
                min_equity,
                min_stress,
                stress_margin,
                maximum,
            ]
        )
    return combined


def main(n):
    begin = time.time()
    load()
    jobs = sorted(REFERENCE)
    result = {jobs[0]: adverse(jobs[0])}
    print("第一组", result[jobs[0]][0], time.time() - begin, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(adverse, k): k for k in jobs[1:]}
        for f in as_completed(tasks):
            result[tasks[f]] = f.result()
            if len(result) % 32 == 0:
                print(len(result), time.time() - begin, flush=True)
    metrics = [result[k][0] for k in jobs]
    buffers = [r for k in jobs for r in result[k][1]]
    edges = np.stack([result[k][2] for k in jobs])
    worst = np.stack([result[k][3] for k in jobs])
    totals = [r for k in sorted(set(x[:-2] for x in jobs)) for r in joined(k, result)]
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    common = "模型 方案 起点 延迟 复投 退出 "
    annual = common + "年 递补 "
    for stem, titles, values in [
        (
            "marks",
            annual
            + "期初 期末 时数 持有分钟 最低权益 最低可平仓 最低压力 最低时点 回撤 回撤时点 滚动最差小时 最差小时起点 成交价最差小时 成交价最差小时起点 最差一分钟 估值偏差 最大敞口 最高敞口时刻 非正权益数 压力不足数 最大核对差 缺价分钟 缺价时段",
            metrics,
        ),
        ("reserve", annual + "缓冲比例 余量 压力余量 压力时刻 权益不足 压力不足", buffers),
        (
            "profiles",
            common
            + "样本 小时 期末 每小时 回撤 滚动最差小时 最差小时结束 成交价最差小时 最差一分钟 最低权益 最低压力 最小高比例缓冲 最高敞口",
            totals,
        ),
    ]:
        path = DEST / (stem + ".csv")
        assert all(len(row) == len(titles.split()) for row in values), (
            stem,
            len(values[0]),
            len(titles.split()),
        )
        write_csv(path, titles.split(), values)
        files[path.name] = digest(path)
    window = DEST / "window.npz"
    np.savez_compressed(window, paths=worst, edges=edges)
    files[window.name] = digest(window)
    frozen(
        DEST / "proof.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            inputs=digest(INPUT / "proof.json"),
            restored=digest(INPUT.parent / "patched/proof.json"),
            engine=digest(Path(__file__).with_name("pressure_mark_observed.py")),
            buffer=LEVELS.tolist(),
            events=len(metrics),
            checks=len(buffers),
            columns="分钟起点 成交价净值 标记价净值 标记价权益 名义金额 压力权益".split(),
            files=files,
            seconds=time.time() - begin,
        ),
    )
    print("总计", len(metrics), len(buffers), len(totals), time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
