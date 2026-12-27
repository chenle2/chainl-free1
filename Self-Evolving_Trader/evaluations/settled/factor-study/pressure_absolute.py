from __future__ import annotations
from pathlib import Path
import sys
import time
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_joint_comparison import TIME, N, BLOCKS, ingest
from pressure_joint_bootstrap import draw
from pressure_integrated_inference import identity
from pressure_audit import HOME, tab

KEY = "4541753dbbeee98747930d3a9d3de8c33dfa411049f33ddc788ce21b14f59ab7"
DEST = HOME / "absolute-83"
PRIOR = HOME / "combined-evidence-65"
CONFIG = DEST.with_suffix(".json")
SET = read(CONFIG)["design"]
M = 24.0 * len(TIME)
STORAGE = {}
HEADER = "试验 编号 策略 参与率 复投 高成本 递补 路径数 每小时 增长基点 最大回撤 最差小时 最差日".split()


def previous():
    evidence = read(PRIOR / "proof.json")
    assert all(digest(PRIOR / f) == d for f, d in evidence["files"].items())
    logs = tab(PRIOR / "corrected.csv")
    source = np.load(PRIOR / "effects.npy", allow_pickle=False, mmap_mode="r")
    assert list(source.shape) == evidence["shape"]
    selection = logs[logs.基准 == "原策略"]
    assert not selection.duplicated(["实验", "编号", "策略", "参与率", "复投"]).any()
    anchors = {}
    for tag in sorted(selection.参照实验.unique()):
        _, cases, _ = ingest(tag)
        for name, _, series, _, vanilla, _ in cases:
            if not vanilla:
                continue
            key = (tag, name[1], name[3], name[4])
            assert key not in anchors
            anchors[key] = series
    output = []
    for item in selection.itertuples(index=False):
        key = (item.参照实验, item.参照编号, item.参与率, item.复投)
        basis = anchors[key]
        vector = source[:, item.序号] + basis
        mean = item.增长基点 if item.复投 else item.每小时
        assert abs(vector.sum() / M - mean) < 1.0e-7, key
        header = [
            item.实验,
            item.编号,
            item.策略,
            item.参与率,
            item.复投,
            0,
            0,
            item.路径数,
            item.每小时,
            item.增长基点,
            item.最大回撤,
            item.最差小时百分比,
            item.最差日百分比,
        ]
        output.append((header, vector))
    return source, output, evidence


def modern(tag):
    where = HOME / tag
    stamp = read(where / "proof.json")
    file = stamp.get("tables") or stamp["files"]
    assert all(digest(where / k) == file[k] for k in ("paths.csv", "daily.npz", "invalid.csv"))
    assert len(tab(where / "invalid.csv")) == 0
    with np.load(where / "daily.npz", allow_pickle=False) as z:
        daily = z["days"]
    grid = tab(where / "paths.csv").rename(
        columns={"高费": "高成本", "相位": "起点", "方案": "编号", "措施": "编号", "方法": "编号"}
    )
    monthly = tag == "monthly-selection-74"
    if monthly:
        grid["策略"] = -1
    assert daily.shape == (len(grid), len(TIME))
    equity = 10000.0 + np.cumsum(daily, axis=1) - daily
    assert np.min(equity) > 0.0
    rate = np.log1p(daily / equity) * 1.0e4
    np.testing.assert_allclose(rate.sum(1) / M, grid.几何基点, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(daily.sum(1) / M, grid.每小时, atol=1.0e-7, rtol=0.0)
    results = []
    for (method, code, share, invest, extra, alternate), group in grid.groupby(HEADER[1:7]):
        phase = 2 if monthly or code in (9, 25, 43) else 1
        assert set(zip(group.起点, group.延迟, strict=True)) == {
            (p, d) for p in range(phase) for d in (180, 600)
        }
        assert len(group) == phase * 2
        keep = group
        if monthly and method in (3, 4):
            rows = group.sort_values(["起点", "延迟"]).index
            np.testing.assert_allclose(daily[rows[:2]], daily[rows[2:]], atol=1.0e-7, rtol=0.0)
            keep = group[group.起点 == 0]
        metric = rate if invest else daily
        value = metric[keep.index].mean(0)
        vals = [
            tag,
            method,
            code,
            share,
            invest,
            extra,
            alternate,
            len(keep),
            keep.每小时.mean(),
            keep.几何基点.mean(),
            keep.回撤.max(),
            keep.最差小时.min(),
            keep.最差日.min(),
        ]
        results.append((vals, value))
    return results


def confirm(papers):
    links = {}
    for header, outcome in papers:
        tag, method, code, part, flag, fee, alt = header[:7]
        if (tag, method, code) not in {
            ("monthly-selection-74", 3, -1),
            ("paired-liquidity-78", 1, 52),
            ("market-direction-81", 0, 52),
        }:
            continue
        k = part, flag, fee, alt
        links.setdefault(k, []).append(outcome)
    assert len(links) == 24
    for paths in links.values():
        assert len(paths) == 3
        for row in paths[1:]:
            np.testing.assert_allclose(paths[0], row, atol=1.0e-7, rtol=0.0)
    return max(float(np.max(np.ptp(np.vstack(tracks), axis=0))) for tracks in links.values())


def build():
    difference, absolute, proof = previous()
    for tag in SET["新增"]:
        absolute.extend(modern(tag))
    error = confirm(absolute)
    tracks = []
    index = {}
    table = []
    for header, series in absolute:
        key = identity(header[4], series)
        if key not in index:
            index[key] = len(tracks)
            tracks.append(series)
        number = index[key]
        np.testing.assert_allclose(tracks[number], series, rtol=0.0, atol=1.1e-6)
        table.append([number, *header])
    values = np.stack(tracks, axis=1)
    calendar = pd.DataFrame(table, columns=["序号", *HEADER])
    assert len(tracks) == calendar.序号.nunique()
    return values, difference, calendar, proof, error


def circular(length):
    rng = np.random.default_rng(SET["全段种子"] + length)
    n = len(TIME)
    size = [length] * (n // length)
    if n % length:
        size.append(n % length)
    widths = np.array(size)
    starts = rng.integers(0, n, size=(N, len(size)), dtype=np.int32)
    stops = starts + widths
    diff = np.zeros((N, n), dtype=np.int16)
    i = np.arange(N)[:, None]
    np.add.at(diff, (i, starts), 1)
    np.add.at(diff, (i, stops % n), -1)
    diff[:, 0] += (stops >= n).sum(1).astype(np.int16)
    weights = np.cumsum(diff, axis=1, dtype=np.int16)
    assert weights.min() >= 0 and (weights.sum(1) == n).all()
    for j in (0, 1, N // 2, N - 1):
        raw = np.concatenate(
            [np.arange(left, right) % n for left, right in zip(starts[j], stops[j], strict=True)]
        )
        np.testing.assert_array_equal(np.bincount(raw, minlength=n), weights[j])
    return weights


def sample(batch):
    a, b = batch
    tracks = STORAGE["days"][:, a:b]
    mean = tracks.mean(0) / 24.0
    simulated = STORAGE["weights"] @ np.ascontiguousarray(tracks)
    sigma = simulated.std(0, ddof=1)
    assert np.all(np.isfinite(sigma))
    z = np.divide(simulated - mean, sigma, out=np.zeros_like(simulated), where=sigma > 1.0e-10)
    upward = np.max(z, axis=1)
    downward = np.max(-z, axis=1)
    points = np.quantile(simulated, [0.025, 0.975], axis=0)
    return a, b, np.column_stack((sigma, points.T)), upward, downward


def law(study, block, keep, parallel, cases):
    begin = time.time()
    weights = draw(block) if keep else circular(block)
    ident = sha256(weights.tobytes()).hexdigest()
    if keep:
        assert ident == study["weights"][str(block)]
    STORAGE["weights"] = weights.astype(float) / M
    table = STORAGE["days"]
    rows = table.shape[1]
    scores = np.empty((rows, 3))
    upper = np.full(N, -np.inf)
    lower = np.full(N, -np.inf)
    absolute = np.full(N, -np.inf)
    seen = np.zeros(rows, np.int64)
    work = []
    for start, end in [(0, cases), (cases, rows)]:
        work.extend((i, min(end, i + 96)) for i in range(start, end, 96))
    with ProcessPoolExecutor(max_workers=parallel, mp_context=get_context("fork")) as pool:
        jobs = [pool.submit(sample, piece) for piece in work]
        for f in as_completed(jobs):
            a, b, section, up, down = f.result()
            scores[a:b] = section
            seen[a:b] += 1
            if a < cases:
                absolute = np.maximum(absolute, up)
            lower = np.maximum(lower, down)
            upper = np.maximum(upper, up)
    assert (seen == 1).all() and np.isfinite(scores).all()
    if keep:
        with np.load(PRIOR / "draws.npz", allow_pickle=False) as z:
            assert np.all(lower >= z[str(block)] - 1.0e-7)
    single = np.quantile(upper, 0.95)
    double = np.quantile(np.maximum(upper, lower), 0.95)
    primary = np.quantile(absolute, 0.95)
    assert 0.0 < primary <= single <= double
    mean = table[:, :cases].mean(0) / 24.0
    sd = scores[:cases, 0]
    valid = sd > 1.0e-10
    stat = np.divide(mean, sd, out=np.zeros_like(mean), where=valid)
    p = (1.0 + N - np.searchsorted(np.sort(upper), stat, side="left")) / (N + 1.0)
    p[~valid] = 1.0
    assert (p > 0.0).all() and (p <= 1.0).all()

    def bound(level):
        return np.where(valid, mean - sd * level, np.minimum(0.0, mean))

    results = np.column_stack((scores[:cases], bound(primary), bound(single), bound(double), p))
    del STORAGE["weights"]
    print("区块", keep, block, primary, single, double, time.time() - begin, flush=True)
    return (
        results,
        dict(single=single, double=double, absolute=primary, digest=ident),
        np.stack((upper, lower, absolute)),
    )


def stress(days):
    total = days.sum(0)
    top = np.partition(days, -10, axis=0)[-10:].sum(0)
    labels = TIME.to_period("M")
    mon = np.stack([days[labels == month].sum(0) for month in labels.unique()])
    by_year = np.stack([days[TIME.year == year].mean(0) / 24.0 for year in range(2023, 2027)])
    np.testing.assert_allclose(mon.sum(0), total, atol=1.0e-7, rtol=0.0)
    return np.column_stack(
        (total / M, (total - top) / M, (total - mon.max(0)) / M, (mon > 0.0).sum(0), by_year.T)
    )


def main(n):
    clock = time.time()
    assert 1 <= n <= 48 and digest(CONFIG) == KEY
    assert N == SET["抽样"] and BLOCKS == SET["日块"] and M == 34896.0
    assert all(digest(Path(f)) == h for f, h in read(CONFIG)["inputs"].items())
    base, difference, metadata, prior, error = build()
    STORAGE["days"] = np.column_stack((base, difference))
    assert np.isfinite(STORAGE["days"]).all()
    print("绝对与增量", base.shape, difference.shape, len(metadata), error, time.time() - clock, flush=True)
    stats = stress(base)
    variants = metadata.序号.to_numpy(dtype=int)
    frame = metadata.copy()
    for j, name in enumerate("评价 去十日 去一月 盈利月 期间2023 期间2024 期间2025 期间2026".split()):
        frame[name] = stats[variants, j]
    np.testing.assert_allclose(
        frame.评价, np.where(frame.复投 == 1, frame.增长基点, frame.每小时), rtol=0.0, atol=1.0e-7
    )
    all_draws = {}
    cutoffs = {}
    for keep in (True, False):
        for block in BLOCKS:
            group = ("年内" if keep else "全段") + str(block)
            labels, cutoffs[group], all_draws[group] = law(prior, block, keep, n, base.shape[1])
            for i, title in enumerate("标准误 单项下限 单项上限 绝对下限 联合下限 双侧下限 调整概率".split()):
                frame[group + title] = labels[variants, i]
    for title in ("绝对下限", "联合下限", "双侧下限"):
        frame["最低" + title] = frame[[k + title for k in cutoffs]].min(1)
    frame["最高调整概率"] = frame[[k + "调整概率" for k in cutoffs]].max(1)
    assert not frame.isna().any().any()
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / "limits.csv"
    write_csv(file, list(frame.columns), frame.to_numpy().tolist())
    trials = DEST / "weights.npz"
    np.savez_compressed(trials, **all_draws)
    main = frame[(frame.试验 == "monthly-selection-74") & (frame.编号 == 3)]
    ids = main.序号.to_numpy(dtype=int)
    assert len(main) == 24
    audit = DEST / "samples.npz"
    np.savez_compressed(audit, ids=ids, values=base[:, ids])
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            reference=digest(PRIOR / "proof.json"),
            columns=base.shape[1],
            additional=difference.shape[1],
            paths=len(frame),
            crosscheck=error,
            draws=N,
            levels=cutoffs,
            seconds=time.time() - clock,
            files={f.name: digest(f) for f in (file, trials, audit)},
        ),
    )
    print(
        "联合范围",
        len(frame),
        frame.序号.nunique(),
        frame[frame.最低联合下限 > 0.0].序号.nunique(),
        time.time() - clock,
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
