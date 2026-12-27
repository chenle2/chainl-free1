from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import csv
import hashlib
import time
import sys
import numpy as np
import pandas as pd
from pressure_audit import HOME, tab, LENGTH
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest

PLAN = HOME / "full-check-01.json"
KEY = "1f4e257cf4fdb5909a9ef1cc7b63f1680ff820c9dd1263c4f175bf73655e962b"
DIR = HOME / "full-check-01"
TAGS = read(PLAN)["design"]["候选集"]


def prepare(tag):
    folder = HOME / tag
    report = read(folder / "evaluation/report.json")
    metadata = read(folder / "receipts.json")
    assert digest(folder / "receipts.json") == report["input"]
    assert all(digest(folder / "evaluation" / k) == v for k, v in report["files"].items())
    all_scores = tab(folder / "evaluation/comparison.csv")
    subset = {(int(r.复投), int(r.版本)): j for j, r in enumerate(all_scores.itertuples())}
    columns = len(subset)
    returns = np.full((columns, 12, sum(LENGTH.values()) // 24), np.nan)
    edges = np.full((columns, 12, LENGTH[2026] // 24), np.nan)
    control = np.zeros((columns, 12, 5), np.float64)
    processed = 0
    for k, sha in metadata["receipts"].items():
        piece = folder / k
        y, o, p = map(int, k.split("-"))
        ref = piece / "verified.json"
        assert digest(ref) == sha
        rec = read(ref)
        for side in ("hourly.npz", "accounts.csv"):
            assert digest(piece / side) == rec["files"][side]
        with (piece / "accounts.csv").open(encoding="utf-8-sig") as f:
            table = list(csv.DictReader(f))
        with np.load(piece / "hourly.npz", allow_pickle=False) as z:
            paths = z["net"]
        assert paths.shape == (len(table), LENGTH[y])
        days = paths.reshape(len(table), -1, 24).sum(2)
        first = sum(LENGTH[a] for a in LENGTH if a < y) // 24
        for i, row in enumerate(table):
            flag, idx = int(row["复投"]), int(row["版本"])
            processed += 1
            if (flag, idx) not in subset:
                continue
            slot = subset[flag, idx]
            pos = p * 2 + int(int(row["延迟"]) == 600)
            assert abs(days[i].sum() - float(row["净收益"])) < 1e-6
            if o:
                edges[slot, pos] = days[i]
                continue
            returns[slot, pos, first : first + len(days[i])] = days[i]
            control[slot, pos, 0] += float(row["交易成本"])
            control[slot, pos, 1] += float(row["资金费"])
            control[slot, pos, 2] += float(row["成交数"])
            control[slot, pos, 3] += float(row["部分"])
            control[slot, pos, 4] += float(row["未成交"])
    assert np.isfinite(returns).all() and np.isfinite(edges).all()
    assert processed == report["valid"]
    np.testing.assert_allclose(returns.mean(axis=(1, 2)) / 24.0, all_scores.每小时, atol=1.0e-8, rtol=0.0)
    f = DIR / f"{tag}.npz"
    np.savez_compressed(f, days=returns, extra=edges, execution=control, keys=np.asarray(list(subset)))
    return tag, digest(f), columns, processed, report["failed"]


def compile_all(workers):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    DIR.mkdir(exist_ok=True, parents=True)
    assert not (DIR / "register.json").exists()
    records = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for done in as_completed([pool.submit(prepare, k) for k in TAGS]):
            row = done.result()
            records.append(row)
            print(row[0], row[2:], flush=True)
    frozen(
        DIR / "register.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            pieces=sorted(records),
            elapsed=time.perf_counter() - started,
        ),
    )
    print(len(records), np.sum(np.array([r[2:] for r in records]), axis=0))


def combined():
    register = read(DIR / "register.json")
    assert register["plan"] == KEY and register["code"] == digest(Path(__file__))
    expected = {k: h for k, h, *_ in register["pieces"]}
    all_rows = []
    keys = []
    values = []
    checks = []
    seen = {}
    for name in TAGS:
        f = DIR / f"{name}.npz"
        assert digest(f) == expected[name]
        with np.load(f, allow_pickle=False) as data:
            daily = data["days"]
            alt = data["extra"]
            entries = data["keys"]
        report = tab(HOME / name / "evaluation/comparison.csv")
        for index, (invest, idx) in enumerate(entries):
            field = report.iloc[index]
            assert field.复投 == invest and field.版本 == idx
            val = daily[index]
            label = hashlib.sha256(
                np.ascontiguousarray(np.round(val, 7)).tobytes()
                + np.ascontiguousarray(np.round(alt[index], 7)).tobytes()
            ).hexdigest()
            fingerprint = int(invest), label
            if fingerprint not in seen:
                seen[fingerprint] = len(keys)
                keys.append([name, int(invest), int(idx), field.方法])
                values.append(val.copy())
                checks.append(alt[index].copy())
            other = seen[fingerprint]
            assert np.max(abs(val - values[other])) < 1.0e-6
            all_rows.append([*keys[other][:3], name, invest, idx, label])
    output = np.stack(values)
    removal = np.stack(checks)
    assert np.isfinite(output).all() and len(output) == len(seen)
    return keys, output, removal, all_rows


def bank():
    keys, raw, alt, link = combined()
    directory = DIR / "bank"
    directory.mkdir(parents=True, exist_ok=True)
    entries = {}
    for key, cols, rows in [
        ("family", "试验 复投 版本 方法", keys),
        ("duplicates", "首轮 复投状态 首号 试验 复投 版本 四年逐日摘要", link),
    ]:
        table = directory / (key + ".csv")
        write_csv(table, cols.split(), rows)
        entries[table.name] = digest(table)
    dates = pd.date_range("2023-01-01", "2026-12-24", freq="D")
    assert len(dates) == raw.shape[-1]
    file = directory / "positions.npz"
    np.savez_compressed(file, raw=raw, alt=alt, year=dates.year.to_numpy())
    entries[file.name] = digest(file)
    frozen(
        directory / "proof.json",
        dict(
            files=entries,
            code=digest(Path(__file__)),
            register=digest(DIR / "register.json"),
            original=len(link),
            unique=len(keys),
            config=KEY,
        ),
    )
    print("保留", len(keys), "原比较", len(link))


if __name__ == "__main__":
    compile_all(int(sys.argv[1]))
    bank()
