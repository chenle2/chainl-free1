from __future__ import annotations
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from hashlib import sha256
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_joint_comparison import TIME, N, DEST, SPEC, KEY, BLOCKS
from pressure_audit import tab

BANK = {}


def draw(block):
    rng = np.random.default_rng(SPEC["随机数"] + block)
    w = np.zeros((N, len(TIME)), dtype=np.int16)
    cursor = 0
    samples = np.array([0, 1, N // 2, N - 1])
    for y in (2023, 2024, 2025, 2026):
        length = int((TIME.year == y).sum())
        count, rest = divmod(length, block)
        sizes = np.array([block] * count + ([rest] if rest else []))
        index = rng.integers(0, length, size=(N, len(sizes)), dtype=np.int32)
        ends = index + sizes[None, :]
        change = np.zeros((N, length), np.int16)
        idx = np.arange(N)[:, None]
        np.add.at(change, (idx, index), 1)
        np.add.at(change, (idx, ends % length), -1)
        change[:, 0] += (ends >= length).sum(axis=1).astype(np.int16)
        final = np.cumsum(change, axis=1, dtype=np.int16)
        assert final.min() >= 0 and np.all(final.sum(axis=1) == length)
        for j in samples:
            selected = np.concatenate(
                [np.arange(a, a + k) % length for a, k in zip(index[j], sizes, strict=True)]
            )
            np.testing.assert_array_equal(np.bincount(selected, minlength=length), final[j])
        w[:, cursor : cursor + length] = final
        cursor += length
    assert cursor == len(TIME) and np.all(w.sum(axis=1) == len(TIME))
    return w


def chunk(key):
    pos, stop = key
    data = BANK["effect"][:, pos:stop]
    mean = data.mean(0) / 24.0
    sampled = BANK["weight"] @ np.ascontiguousarray(data)
    sigma = sampled.std(0, ddof=1)
    valid = sigma > 1.0e-10
    value = np.zeros_like(sampled)
    value[:, valid] = (mean[valid] - sampled[:, valid]) / sigma[valid]
    maximum = value.max(1)
    limits = np.quantile(sampled, [0.025, 0.975], axis=0).T
    return pos, stop, np.column_stack((sigma, limits)), maximum


def run(block, n):
    raw = draw(block)
    receipt = sha256(raw.tobytes()).hexdigest()
    BANK["weight"] = raw.astype(np.float64) / float(24 * len(TIME))
    effect = BANK["effect"]
    num = effect.shape[1]
    result = np.zeros((num, 3))
    maximum = np.zeros(N)
    tasks = [(i, min(num, i + 96)) for i in range(0, num, 96)]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(chunk, k) for k in tasks]):
            pos, last, data, local = f.result()
            result[pos:last] = data
            maximum = np.maximum(maximum, local)
    level = float(np.quantile(maximum, 0.95))
    mean = effect.mean(0) / 24.0
    sigma = result[:, 0]
    good = sigma > 1.0e-10
    adjusted = mean - level * sigma
    p = np.ones_like(mean)
    p[good] = (1.0 + N - np.searchsorted(np.sort(maximum), mean[good] / sigma[good], side="left")) / (N + 1.0)
    assert level > 0 and np.isfinite(adjusted).all()
    assert (p > 0.0).all() and (p <= 1.0).all()
    del BANK["weight"]
    return np.column_stack((result, adjusted, p)), receipt, level, maximum


def main(n):
    begin = time.time()
    proof = read(DEST / "basis.json")
    assert proof["plan"] == KEY and proof["code"] == digest(
        Path(__file__).with_name("pressure_joint_comparison.py")
    )
    assert all(digest(DEST / k) == v for k, v in proof["files"].items())
    source = np.load(DEST / "effects.npy", allow_pickle=False, mmap_mode="r")
    BANK["effect"] = source
    entries = tab(DEST / "index.csv")
    lookup = entries.序号.to_numpy(dtype=np.int64)
    np.testing.assert_allclose(source.mean(0)[lookup] / 24.0, entries.评价增量, atol=1.0e-8, rtol=0.0)
    signs = {}
    limits = {}
    trace = {}
    for b in BLOCKS:
        mat, signs[str(b)], limits[str(b)], trace[str(b)] = run(b, n)
        for c, title in enumerate(["标准误", "单项下限", "单项上限", "校正下限", "调整概率"]):
            entries[str(b) + "日" + title] = mat[lookup, c]
        print(b, limits[str(b)], time.time() - begin, flush=True)
    entries["最低下界"] = entries[[str(b) + "日校正下限" for b in BLOCKS]].min(axis=1)
    file = DEST / "corrected.csv"
    write_csv(file, list(entries.columns), entries.to_numpy().tolist())
    sample = DEST / "sampling.npz"
    np.savez_compressed(sample, **trace)
    frozen(
        DEST / "proof.json",
        dict(
            method=digest(Path(__file__)),
            basis=digest(DEST / "basis.json"),
            files={file.name: digest(file), sample.name: digest(sample)},
            weights=signs,
            levels=limits,
            draws=N,
            seconds=time.time() - begin,
        ),
    )
    print("校正完成", len(entries), source.shape, time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
