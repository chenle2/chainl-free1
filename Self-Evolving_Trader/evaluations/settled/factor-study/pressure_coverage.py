from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_align import retrieve
from pressure_supplement import SOURCE, normalized
from pressure_inputs import CASES, load_data


def collect(root, code):
    tag = read(root / "aligned.json")
    files = {}
    arrays = {}
    holes = {}
    for y, o in CASES:
        frame = load_data(y, o, False)
        file = root / f"{y}-{o}.npz"
        assert digest(file) == tag["files"][file.name]
        with np.load(file, allow_pickle=False) as f:
            assert np.array_equal(f["spans"], frame.spans) and np.array_equal(f["clock"], frame.clock)
            values = f["values"]
        arrays[y, o] = frame, values
        files[file.name] = digest(file)
        for i, (a, b) in enumerate(frame.spans):
            original = values[i, : 170 + b - a]
            active = frame.series[i, 790 : 960 + b - a, :, 8] > 0.0
            absent = ~np.isfinite(original[:, :, 3]) & active
            for k, j in np.argwhere(absent):
                stamp = int(frame.clock[a]) + (int(k) - 170) * 3600
                key = str(frame.symbols[a, j]), utc(stamp)[:7]
                holes.setdefault(key, []).append((y, o, i, k, j, stamp))
    return arrays, holes, files


def fetch(category, asset, month):
    rows = retrieve(category, asset, month)
    time.sleep(0.5)
    if not rows:
        return asset, month, {}
    frame = normalized(rows, category, month)
    return asset, month, {int(r[0]): r[[1, 2, 3, 4, 6, 8]] for r in frame}


def patch(category):
    assert category in ["premium", "index"]
    root = SOURCE / category
    dest = root / "matched"
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest / "proof.json").exists()
    data, holes, files = collect(root, category)
    print("待复核", category, len(holes), sum(map(len, holes.values())), flush=True)
    observations = []
    inputs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(fetch, category, s, k) for s, k in holes]):
            s, k, rows = f.result()
            if rows:
                proof = SOURCE / "complement" / category / f"{s}-{k}.json"
                inputs[proof.name] = digest(proof)
            targets = holes[s, k]
            matches = 0
            count = 0
            maxdiff = 0.0
            for y, o, i, j in set((y, o, i, j) for y, o, i, _, j, _ in targets):
                view, values = data[y, o]
                first, last = view.spans[i]
                start = int(view.clock[first]) - 170 * 3600
                for h in range(170 + last - first):
                    tick = start + 3600 * h
                    if tick not in rows:
                        continue
                    known = values[i, h, j]
                    if not np.isfinite(known[3]):
                        continue
                    diff = float(np.abs(known[:4] - rows[tick][:4]).max())
                    maxdiff = max(maxdiff, diff)
                    count += 1
                    if np.allclose(known[:4], rows[tick][:4], rtol=1.0e-6, atol=1.0e-8):
                        matches += 1
            mapped = 0
            if count > 0 and matches == count:
                for y, o, i, h, j, tick in targets:
                    if tick in rows:
                        data[y, o][1][i, h, j] = rows[tick]
                        mapped += 1
            observations.append([s, k, len(targets), mapped, count, matches, maxdiff])
    totals = []
    verified = {}
    for (y, o), (view, values) in data.items():
        for i, (a, b) in enumerate(view.spans):
            current = view.series[i, 958 : 958 + b - a, :, 8] > 0.0
            available = np.isfinite(values[i, 168 : 168 + b - a, :, 3]) & current
            totals.append([int(y), int(o), utc(view.clock[a])[:7], int(current.sum()), int(available.sum())])
        f = dest / f"{y}-{o}.npz"
        np.savez_compressed(
            f, values=values, spans=view.spans, clock=view.clock, symbols=view.symbols[view.spans[:, 0]]
        )
        verified[f.name] = digest(f)
    for name, cols, table in [
        ("joined", "名称 月份 缺失 补回 重叠 一致 最大价格偏差", sorted(observations)),
        ("coverage", "年度 递补 期间 交易中 可用", totals),
    ]:
        f = dest / (name + ".csv")
        write_csv(f, cols.split(), table)
        verified[f.name] = digest(f)
    normal = [k for k in totals if not k[1]]
    frozen(
        dest / "proof.json",
        dict(
            program=digest(Path(__file__)),
            prior=digest(root / "aligned.json"),
            data=files,
            inputs=inputs,
            files=verified,
            active=sum(v[3] for v in normal),
            observed=sum(v[4] for v in normal),
        ),
    )
    print(
        "核验",
        category,
        read(dest / "proof.json")["active"],
        read(dest / "proof.json")["observed"],
        len(observations),
        sum(x[3] for x in observations),
    )


if __name__ == "__main__":
    patch(sys.argv[1])
