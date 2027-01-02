from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_single_opportunity import OUTPUT as PRIOR
from pressure_audit import CASES, HOME, tab

from sim.context_library import audit_grid, enrich, interval
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "opportunity-context-236"
PLAN = OUTPUT.with_suffix(".json")
KEY = "4e76caaefc117184d23c3938dad82e49f3cc1bbf3eafc5a8f8fb5142b4512f9c"
SPEC = read(PLAN)["design"]


def verified():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究依据变化",
    )
    check = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/context_library.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in check.items())
            and all(digest(OUTPUT / k) == v for k, v in saved["files"].items()),
            "实验结果已变化",
        )
        return None
    return check


INTEREST = HOME / "positions-54"
RAW = {}


def source(k, s):
    y, a = k
    file = INTEREST / f"{y}-{a}.npz"
    require(digest(file) == read(INTEREST / "proof.json")["files"][file.name], "持仓资料摘要变化")
    with np.load(file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["clock"], s["clock"])
        np.testing.assert_array_equal(f["symbols"], s["symbols"][s["ranges"][:, 0]])
        positions = f["factors"]
    aux = []
    for tag in ("premium/daily-match", "index/daily-match", "spot/clean"):
        folder = HOME / "external" / tag
        for variant in [a, 1 - a] if y == 2026 else [0]:
            path = folder / f"{y}-{variant}.npz"
            require(digest(path) == read(folder / "proof.json")["files"][path.name], "第三方行情摘要变化")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["clock"], s["clock"])
                np.testing.assert_array_equal(f["spans"], s["ranges"])
                if np.array_equal(s["symbols"][s["ranges"][:, 0]], f["symbols"]):
                    aux.append(f["values"])
                    break
    require(len(aux) == 3, "期现行情无法对齐")
    return positions, aux


def features(key):
    s = RAW[key]
    position, raw = source(key, s)
    names = read(INTEREST.with_suffix(".json"))["design"]["字段"]
    x = []
    allowed = []
    guarded = []
    for i, (a, b) in enumerate(s["ranges"]):
        args = [s[k][a:b] for k in ("clock", "tape", "mark", "market", "weights", "blocked")] + [
            position[a:b]
        ]
        extra = [u[i] for u in raw]
        value, mask, safe, fields, groups = enrich(*args, extra, names, SPEC)
        cutoff = (b - a) // 2
        early = [r[:cutoff].copy() for r in args]
        early[1][-1, SPEC["确认"] :] = np.nan
        early[2][-1, SPEC["确认"] :] = np.nan
        shorter = enrich(*early, [t[: 168 + cutoff] for t in extra], names, SPEC)
        for long, test in zip((value, mask, safe), shorter[:3], strict=True):
            np.testing.assert_array_equal(long[:cutoff], test)
        x.append(value)
        allowed.append(mask)
        guarded.append(safe)
    prefix = f"data-{key[0]}-{key[1]}"
    archive = {}
    for name, value in (
        ("clock", s["clock"]),
        ("symbols", s["symbols"]),
        ("base", s["selected-15-0"]),
        ("x", np.concatenate(x)),
        ("eligible", np.concatenate(allowed)),
        ("safe", np.concatenate(guarded)),
        ("ranges", s["ranges"]),
    ):
        file = OUTPUT / "blocks" / (prefix + "-" + name + ".npy")
        np.save(file, value, allow_pickle=False)
        archive[str(file.relative_to(OUTPUT))] = digest(file)
    return archive, fields, groups


def verify_payoffs(job):
    e, lev, alt = job
    result = []
    cert = read(PRIOR / "proof.json")["labels"]
    bounds = (*CASES[:3], (2026, alt))
    for y, k in bounds:
        name = f"labels/{e}-{lev}-{y}-{k}.npz"
        require(digest(PRIOR / name) == cert[name], "已结清回报不符")
        with np.load(PRIOR / name, allow_pickle=False) as z:
            result.append((z["values"], z["status"]))
    clock = np.concatenate([RAW[k]["clock"] for k in bounds])
    window = interval(clock, SPEC["偏移"])
    val, status = (np.concatenate([r[j] for r in result])[window] for j in (0, 1))
    peak, count = audit_grid(val, status, SPEC["目标"])
    daily = tab(PRIOR / "daily.csv")
    variants = np.where(daily.日期 + 86400 <= RAW[2026, 0]["clock"][0], 0, alt)
    v = daily[
        (daily.环境 == e) & (daily.倍数 == lev) & (daily.名单 == variants) & (daily.组别 == 0)
    ].sort_values("日期")
    np.testing.assert_array_equal(clock[window][::24], v.日期)
    np.testing.assert_allclose(peak, v.最高净额, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(count, v.达标路径)
    events = np.lib.stride_tricks.sliding_window_view(count > 0, 30).sum(1)
    return [
        *job,
        len(peak),
        int((count > 0).sum()),
        int(events.max()),
        int((events == 30).sum()),
        int((status == 1).sum()),
        int((status == 2).sum()),
        int((status == 3).sum()),
    ]


def main(workers):
    start = time.monotonic()
    meta = verified()
    if meta is None:
        return
    require(not SPEC["实盘"], "必须为研究环境")
    RAW.update(load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 6))
    (OUTPUT / "blocks").mkdir(exist_ok=True, parents=True)
    ready = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(features, k) for k in CASES]
        results = list(
            pool.map(verify_payoffs, [(e, l, a) for e in SPEC["环境"] for l in SPEC["倍数"] for a in (0, 1)])
        )
        inputs = [f.result() for f in futures]
    files = {k: v for entry, _, _ in inputs for k, v in entry.items()}
    labels, definitions = inputs[0][1:]
    require(all(t[1:] == inputs[0][1:] for t in inputs) and len(labels) == len(set(labels)), "输入标签重复")
    write_csv(
        OUTPUT / "coverage.csv",
        ["环境", "杠杆", "名单", "天数", "可能达标", "单月最多", "满30窗口", "强平", "缺失", "未结清"],
        results,
    )
    frozen(
        OUTPUT / "proof.json",
        {
            **meta,
            "files": {"coverage.csv": digest(OUTPUT / "coverage.csv")},
            "arrays": files,
            "fields": labels,
            "groups": definitions,
            "prep": ready - start,
            "elapsed": time.monotonic() - start,
        },
    )
    print("核对完毕", len(labels), len(files), len(results), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
