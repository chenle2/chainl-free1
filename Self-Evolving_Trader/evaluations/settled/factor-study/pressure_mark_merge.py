from __future__ import annotations
import sys
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from pressure_audit import tab
from pressure_mark_gaps import GAPS
from pressure_align_mark import OUT
from pressure_prepared import load_cache
from pressure_mark_archives import KEY, DIR, path

TARGET = DIR / "patched"
REGISTRY = {}
DATA = {}
TOKENS = {}


def acquire():
    proof = read(OUT / "proof.json")
    corrections = read(GAPS / "proof.json")
    assert corrections["source"] == digest(Path(__file__).with_name("pressure_mark_gaps.py")) and corrections[
        "original"
    ] == digest(OUT / "proof.json")
    assert corrections["plan"] == KEY == proof["config"]
    assert all(digest(GAPS / k) == v for k, v in corrections["files"].items())
    assert digest(OUT / "missing.csv") == proof["files"]["missing.csv"]
    catalog = {r["file"]: r for r in corrections["catalog"]}
    for r in tab(OUT / "missing.csv").itertuples():
        name = f"{r.合约}-{r.日期}.npz"
        meta = catalog[name]
        assert all(digest(GAPS / n) == v for n, v in meta["parts"].items())
        assert digest(GAPS / name) == meta["digest"]
        if meta["archive"]:
            assert digest(path(r.合约, r.日期)) == meta["archive"]
        REGISTRY.setdefault((r.年, r.递补, r.序号), []).append((r.合约, r.日期, name))
    for key, values in load_cache().items():
        DATA[key] = values[0]
    TOKENS.update(proof["files"])


def patch(key):
    y, o, m = key
    src = DATA[y, o]
    a, b = src.spans[m]
    start = int(src.clock[a])
    name = f"{y}-{o}-{m}.npy"
    file = OUT / name
    assert digest(file) == TOKENS[name]
    current = np.load(file, allow_pickle=False)
    expected = np.repeat(src.hour[a:b, :, 5] > 0.0, 60, axis=0)
    raw = current.reshape(-1, 20, 4)
    initial = (~np.isfinite(raw[:, :, 3])) & expected
    count = int(initial.sum())
    update = 0
    conflicts = 0
    missing = []
    for sym, day, part in REGISTRY.get(key, []):
        j = list(src.symbols[a]).index(sym)
        with np.load(GAPS / part, allow_pickle=False) as z:
            ids = (z["time"] - start) // 60
            valid = z["source"] != 0
            alternate = z["bars"]
        assert len(ids) == 1440 and ids.min() >= 0 and ids.max() < len(raw)
        selected = initial[ids, j] & valid
        available = np.isfinite(raw[ids, j, 3]) & valid
        conflicts += int((np.max(abs(raw[ids[available], j] - alternate[available]), axis=1) > 1.0e-8).sum())
        raw[ids[selected], j] = alternate[selected]
        update += int(selected.sum())
    absent = (~np.isfinite(raw[:, :, 3])) & expected
    for i, j in zip(*np.nonzero(absent)):
        missing.append([*key, src.symbols[a, j], int(start + i * 60), utc(start + i * 60)])
    assert update + len(missing) == count
    output = None
    if update:
        np.save(TARGET / name, current, allow_pickle=False)
        output = digest(TARGET / name)
    return [*key, int(expected.sum()), count, update, len(missing), conflicts], missing, name, output


def main(n):
    start = time.time()
    acquire()
    TARGET.mkdir(exist_ok=True, parents=True)
    keys = [(*key, k) for key in DATA for k in range(12)]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        result = list(pool.map(patch, keys))
    rows = [q[0] for q in result]
    missed = [v for q in result for v in q[1]]
    completed = {f: h for _, _, f, h in result if h}
    files = {}
    for stem, titles, entries in [
        ("summary", "年 递补 月序 应有分钟 原缺口 补充 仍缺 交叉差异", rows),
        ("missing", "年 递补 月序 合约 时刻 UTC", missed),
    ]:
        file = TARGET / (stem + ".csv")
        write_csv(file, titles.split(), entries)
        files[file.name] = digest(file)
    frozen(
        TARGET / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            source=digest(OUT / "proof.json"),
            extra=digest(GAPS / "proof.json"),
            patches=completed,
            files=files,
            seconds=time.time() - start,
        ),
    )
    print(len(rows), np.sum(np.array(rows)[:, 3:], axis=0), len(completed))


if __name__ == "__main__":
    main(int(sys.argv[1]))
