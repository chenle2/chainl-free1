from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from dataclasses import replace
import sys
import time
import numpy as np
from pressure_shock_orders import setup
from pressure_target_ceiling import trial
from pressure_replicate_rotation import calibrated, BOOK, SOURCES
from pressure_equal_windows import basis
from pressure_prepared import STORAGE
from pressure_net_orders import WEIGHTS
from pressure_transfer_review import relative_strength, evaluate_transfer, target
from pressure_recent_replay import collect, instructions, allocation, execute, initial, BEGIN, STOP
from pressure_rotation_note import seal
from pressure_audit import HOME, tab
from sim.portfolio_rotation import combine_targets
from sim.rotation_strategy import allocated_shorts
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "conflict-transfer-101"
CONFIG = DEST.with_suffix(".json")
KEY = "ebe24d98f1cfebb8a8cf924755ac2bc38d2147dfac34c9526cc365576559da9c"
SET = read(CONFIG)["design"]
PREPARED = {}


def proposals(one, weak, full, features):
    for variant in (weak, full):
        np.testing.assert_allclose(variant[one >= 0.0], one[one >= 0.0], atol=1.0e-9, rtol=0.0)
        np.testing.assert_allclose(
            np.minimum(variant, 0.0).sum(1), np.minimum(one, 0.0).sum(1), atol=1.0e-8, rtol=0.0
        )
    each = evaluate_transfer(one, full, features, 1.0e-8)
    baseline, muted, adjusted = [combine_targets(x, 6, 1) for x in (one, weak, full)]
    pooled = evaluate_transfer(baseline, adjusted, features, 1.0e-8)
    decisions = []
    for i in range(len(SET["规则"])):
        if i == 11:
            result = combine_targets(target(one, weak, full, each, 3), 6, 1)
        else:
            result = target(baseline, muted, adjusted, pooled, i)
        assert abs(result).max() <= 0.25000001 and abs(result).sum(1).max() <= 1.00000001
        np.testing.assert_allclose(result.sum(1), baseline.sum(1), atol=1.0e-8, rtol=0.0)
        decisions.append(result)
    return np.stack(decisions), pooled


def month(key):
    y, o, m = key
    times, names, _, live, positions, clock = BOOK[key]
    _, closes, enabled, total, buy, _, _ = SOURCES[key]
    assert np.array_equal(enabled, live)
    levels = positions[934:-2][:, :, [0, 3, 4]]
    features = relative_strength(
        clock, times[934:-2], closes[934:-2], total[934:-2], buy[934:-2], levels, 6, 24
    )
    _, _, _, score, valid, params = basis(key)
    start, end = STORAGE[y, o][0].spans[m]
    one = STORAGE[y, o][1][47][start:end]
    small = allocated_shorts(one, score, valid, replace(params.turnover, strength=0.25))
    full = allocated_shorts(one, score, valid, params.turnover)
    data, track = proposals(one, small, full, features)
    for i, j in [(0, 52), (1, 13)]:
        np.testing.assert_allclose(data[i], WEIGHTS[y, o, 56][j][start:end], atol=1.0e-8, rtol=0.0)
    for n in (6, 72, 159):
        partial = relative_strength(
            clock[:n],
            times[934 : 958 + n],
            closes[934 : 958 + n],
            total[934 : 958 + n],
            buy[934 : 958 + n],
            levels[: 24 + n],
            6,
            24,
        )
        np.testing.assert_allclose(features[:n], partial, atol=1.0e-10, rtol=0.0, equal_nan=True)
        tested, _ = proposals(one[:n], small[:n], full[:n], partial)
        np.testing.assert_allclose(data[:, :n], tested, atol=1.0e-10, rtol=0.0)
    activity = []
    for index, goal in enumerate(data):
        adjusted = np.abs(goal - data[0]).sum(1)
        close_long = np.any((data[1] > 1.0e-8) & (abs(goal - data[1]) > 1.0e-8), axis=1)
        sign_change = np.any(goal * data[1] < -1.0e-10, axis=1)
        activity.append(
            [
                y,
                o,
                m + 1,
                index,
                len(goal),
                int(track.active.sum()),
                int(track.valid.sum()),
                int(((track.opposing >= 3) & track.valid).sum()),
                int((adjusted > 1.0e-8).sum()),
                adjusted.sum(),
                int(close_long.sum()),
                int(sign_change.sum()),
            ]
        )
    return data, activity


def recover(value):
    result = 6.0 * np.diff(value, axis=0, prepend=np.zeros_like(value[:1]))
    for i in range(6, len(result)):
        result[i] += result[i - 6]
    result[abs(result) < 1.0e-11] = 0.0
    np.testing.assert_allclose(combine_targets(result, 6, 1), value, atol=1.0e-9, rtol=0.0)
    return result


def nearby(state):
    dataset = collect(state)
    packets = instructions(dataset)
    profile = tab(HOME / "recent-replay-96" / "profiles.csv")
    clock = np.arange(BEGIN, STOP + 3600, 3600)
    p = dataset[0].panel
    length = len(clock) + 24
    bars = p.time[-length:]
    position = dataset[2][-length:, :][:, :, [0, 3, 4]]
    info = relative_strength(
        clock, bars, p.close[-length:], p.volume[-length:], p.buy[-length:], position, 6, 24
    )
    version, _ = proposals(
        *[recover(allocation(dataset, q, len(clock) - 1, len(clock))[0]) for q in (13, 105, 52)], info[-1:]
    )
    selected = evaluate_transfer(version[1], version[0], info[-1:], 1.0e-8)
    first = seal(STOP, False)["choice"]
    assert int(selected.opposing[0]) == first["votes"]
    np.testing.assert_allclose(
        selected.contrasts[0], np.subtract(first["increased"], first["reduced"]), atol=1.0e-6, rtol=0.0
    )
    reports = []
    for first in (0, 24, 48):
        local = [recover(allocation(dataset, q, first, len(packets))[0]) for q in (13, 105, 52)]
        goals, comparison = proposals(*local, info[first:-1])
        for limit in SET["资金"]:
            for lag in SET["延迟"]:
                for label, targets in enumerate(goals):
                    book = initial()
                    state_path = [book.cash]
                    for idx, p in enumerate(packets[first:]):
                        proposal = dict(
                            weights=targets[idx],
                            code=52,
                            lag=lag,
                            threshold=0.01,
                            due=True,
                            safety=8,
                            reinvest=0,
                        )
                        book, _ = execute(p, book, limit, proposal)
                        state_path.append(book.cash)
                    path = np.array(state_path)
                    if label < 3:
                        code = [52, 13, 105][label]
                        old = profile[
                            (profile.偏移 == first)
                            & (profile.策略 == code)
                            & (profile.上限 == limit)
                            & (profile.延迟 == lag)
                        ]
                        assert len(old) == 1 and abs(old.iloc[0].期末 - book.cash) < 1.0e-6
                    gap = abs(targets - goals[0]).sum(1) > 1.0e-8
                    reports.append(
                        [
                            label,
                            first,
                            limit,
                            lag,
                            len(targets),
                            book.cash - 10000.0,
                            (book.cash - 10000.0) / len(targets),
                            int(comparison.valid.sum()),
                            int(gap.sum()),
                            100.0 * np.max(1.0 - path / np.maximum.accumulate(path)),
                        ]
                    )
    return reports


def run_one(job):
    cap, delay, mode = job
    scopes = [("原名单", 2023, 1), ("末年替换", 2023, 1), ("早期", 2022, 1)]
    scopes.extend(("滚动", year, m) for year in range(2023, 2026) for m in range(1, 13))
    data = {k: positions[mode] for k, positions in PREPARED.items()}
    return [trial((cap, 0.75, mode, delay), sample, data) for sample in scopes]


def main(state, n):
    start = time.time()
    assert (
        1 <= n <= 30
        and digest(CONFIG) == KEY
        and all(digest(Path(f)) == h for f, h in read(CONFIG)["inputs"].items())
    )
    setup()
    calibrated()
    source = sorted(SOURCES)
    assert len(source) == 72
    observations = {source[0]: month(source[0])}
    with ProcessPoolExecutor(max_workers=min(n, 8), mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(month, k): k for k in source[1:]}
        for f in as_completed(tasks):
            observations[tasks[f]] = f.result()
    evidence = [v for k in source for v in observations[k][1]]
    for y, o in STORAGE:
        PREPARED[y, o] = np.concatenate([observations[y, o, i][0] for i in range(12)], axis=1)
        assert PREPARED[y, o].shape == (12, len(STORAGE[y, o][0].clock), 20)
    print("月度信号一致", len(evidence), time.time() - start, flush=True)
    near = nearby(state)
    print("近期一致", len(near), time.time() - start, flush=True)
    jobs = [(v, d, i) for v in SET["资金"] for d in SET["延迟"] for i in range(len(SET["规则"]))]
    samples = {jobs[0]: run_one(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(run_one, k): k for k in jobs[1:]}
        for f in as_completed(active):
            samples[active[f]] = f.result()
            if len(samples) % 12 == 0:
                print("复算", len(samples), time.time() - start, flush=True)
    cases = [row for k in jobs for row in samples[k]]
    assert len(cases) == 1872
    good = [r[0] for r in cases if r[0]]
    monthly = [v for r in cases for v in r[1]]
    gaps = [r[-1] for r in cases if r[-1]]
    captions = {}
    for name in ("profiles", "months", "failed"):
        p = HOME / "short-limit-91" / (name + ".csv")
        assert digest(p) == read(p.parent / "proof.json")["files"][p.name]
        captions[name] = ["满档强度" if c == "比例" else c for c in tab(p).columns]
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, columns, entries in [
        ("profiles", captions["profiles"], good),
        ("months", captions["months"], monthly),
        ("failed", captions["failed"], gaps),
        ("near", "方式 偏移 上限 延迟 小时 净收益 每小时 具备证据 目标变化 回撤".split(), near),
        (
            "activity",
            "年 递补 月 方式 时数 权重有差 满足观测 至少三项 已改动 意向差总和 净多头变化 方向切换".split(),
            evidence,
        ),
    ]:
        file = DEST / (name + ".csv")
        assert all(len(r) == len(columns) for r in entries)
        write_csv(file, columns, entries)
        files[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            policy=digest(Path(__file__).with_name("pressure_transfer_review.py")),
            files=files,
            elapsed=time.time() - start,
        ),
    )
    print("冲突记录", len(good), len(monthly), len(gaps), time.time() - start)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
