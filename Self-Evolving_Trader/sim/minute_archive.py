from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from .feedback import require
from .group_ledger import read
from .regime_observation import digest


def checksum(file):
    result = sha256()
    with file.open("rb") as stream:
        for piece in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(piece)
    return result.hexdigest()


def save_array(folder, name, array):
    file = folder / (name + ".npy")
    data = np.asarray(array)
    require(not data.dtype.hasobject and file.parent == folder and not file.is_symlink(), "仅支持非对象数组")
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as stream:
            np.save(stream, data, allow_pickle=False)
    stored = np.load(file, mmap_mode="r", allow_pickle=False)
    require(stored.shape == data.shape and stored.dtype == data.dtype, "快照类型变化")
    for begin in range(0, len(data), 96):
        np.testing.assert_array_equal(stored[begin : begin + 96], data[begin : begin + 96])
    return {
        "sha": checksum(file),
        "dtype": data.dtype.str,
        "shape": list(data.shape),
        "size": file.stat().st_size,
    }


def load_arrays(folder, manifest, workers):
    def fetch(item):
        key, meta = item
        file = folder / (key + ".npy")
        require(
            file.parent == folder
            and not file.is_symlink()
            and file.stat().st_size == meta["size"]
            and checksum(file) == meta["sha"],
            "分钟数据摘要有误",
        )
        v = np.load(file, mmap_mode="r", allow_pickle=False)
        require(
            list(v.shape) == meta["shape"] and v.dtype.str == meta["dtype"] and not v.flags.writeable,
            "只读档案变化",
        )
        return key, v

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(fetch, manifest.items()))


def certified_arrays(path, expected, workers):
    proof = path / "proof.json"
    require(digest(proof) == expected, "快照登记不符")
    meta = read(proof)
    require(meta["matched"] and digest(path.with_suffix(".json")) == meta["plan"], "快照未完成核对")
    require(digest(Path(__file__)) == meta["model"], "校验程序变化")
    return load_arrays(path / "blocks", meta["manifest"], workers)


def season(data, key):
    prefix = f"{key[0]}-{key[1]}-"
    return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}
