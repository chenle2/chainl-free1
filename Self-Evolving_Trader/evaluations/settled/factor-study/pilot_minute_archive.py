from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA, YEARS, portion
from pilot_leveraged_calendar import (
    CALENDAR,
    CONFIGS,
    INPUTS,
    SPANS,
    batch,
    combinations,
    setup,
)
from pilot_leveraged_calendar import OUTPUT as ORIGINAL
from pilot_leveraged_calendar import SPEC as PRESET
from pressure_audit import HOME

from sim.calendar_windows import full_months, pieces
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.minute_archive import certified_arrays, load_arrays, save_array, season
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "minute-cache-175"
PLAN = OUTPUT.with_suffix(".json")
KEY = "2e566acb50eb2ce2d609bba8eb5042c3dd78eac5b330811bfcbc675a988abbb2"
SPEC = read(PLAN)["design"]
CORE = ("clock", "ranges", "lots", "market", "tape", "mark")
EXTRA = ("weights", "blocked", "spot", "ordering")


def snapshot():
    manifest = {}
    for key in YEARS[1:]:
        raw = portion(key, 0, 12)
        source = dict(zip(CORE + EXTRA, raw, strict=True))
        source["symbols"] = np.asarray(DATA[key].symbols, dtype=str)
        for entry, *_ in PRESET["执行环境"]:
            for arm in PRESET["策略"]:
                parts = INPUTS[entry, arm, key]
                selected = parts[6]
                allowed = parts[7]
                source[f"selected-{entry}-{arm}"] = selected
                source[f"allowed-{entry}-{arm}"] = allowed
        for name, array in source.items():
            stem = f"{key[0]}-{key[1]}-{name}"
            manifest[stem] = save_array(OUTPUT / "blocks", stem, array)
        print("已记录", key, len(manifest), flush=True)
    return manifest


def restore(data):
    INPUTS.clear()
    for key in YEARS[1:]:
        source = season(data, key)
        common = tuple(source[n] for n in CORE)
        for entry, *_ in PRESET["执行环境"]:
            for arm in PRESET["策略"]:
                INPUTS[entry, arm, key] = (
                    *common,
                    source[f"selected-{entry}-{arm}"],
                    source[f"allowed-{entry}-{arm}"],
                )
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        clock = [season(data, key)["clock"] for key in keys]
        CONFIGS[alt] = np.concatenate(clock)
        CALENDAR[alt] = full_months(CONFIGS[alt], PRESET["时区"])
        lengths = list(map(len, clock))
        for label, first, end in CALENDAR[alt]:
            SPANS[alt, label] = [(keys[i], a, b) for i, a, b in pieces(lengths, first, end)]


def load_verified(expected, threads):
    require(digest(PLAN) == KEY, "档案计划变化")
    for f, h in read(PLAN)["inputs"].items():
        if f.endswith((".py", ".json")):
            require(digest(Path(f)) == h, "归档程序或输入条件变化")
    cert = read(OUTPUT / "proof.json")
    require(cert["script"] == digest(Path(__file__)), "载入脚本不同")
    arrays = certified_arrays(OUTPUT, expected, threads)
    restore(arrays)
    return {key: season(arrays, key) for key in YEARS[1:]}


def validate(workers):
    jobs = combinations()
    require(len(jobs) == SPEC["方法数"], "回放参数变化")
    batch(jobs[0])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        result = list(pool.map(batch, jobs))
    rows = [r for block, _ in result for r in block]
    require(len(rows) == SPEC["样本数"], "缺少整月回放")
    header = (ORIGINAL / "months.csv").open(encoding="utf-8-sig").readline().strip().split(",")
    compare = OUTPUT / "results.csv"
    write_csv(compare, header, rows)
    require(digest(compare) == digest(ORIGINAL / "months.csv"), "月度摘要不同")
    with np.load(ORIGINAL / "daily.npz", allow_pickle=False) as prior:
        expected = prior["ledger"]
    require(len(expected) == len(rows), "逐日窗口数不符")
    width = SPEC["行数"]
    for i, (group, actual) in enumerate(result):
        require(len(group) == width, "月份不完整")
        np.testing.assert_array_equal(actual, expected[i * width : (i + 1) * width])
    return len(rows), digest(compare)


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "冻结依据变化",
    )
    proof = OUTPUT / "proof.json"
    if proof.exists():
        load_verified(digest(proof), 4)
        print("缓存再次核验成功")
        return
    setup()
    prep = time.monotonic()
    manifest = snapshot()
    stored = time.monotonic()
    restore(load_arrays(OUTPUT / "blocks", manifest, 4))
    loaded = time.monotonic()
    print("准备、存档、只读复核", prep - start, stored - prep, loaded - stored, flush=True)
    matched, signature = validate(workers)
    result = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/minute_archive.py")),
        "manifest": manifest,
        "matched": matched,
        "files": {"results.csv": signature},
        "prepare": prep - start,
        "storage": stored - prep,
        "load": loaded - stored,
        "replay": time.monotonic() - loaded,
    }
    frozen(proof, result)
    print("全部复核", matched, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
