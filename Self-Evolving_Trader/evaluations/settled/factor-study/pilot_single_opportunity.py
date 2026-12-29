from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_leveraged_calendar import CONFIGS, INPUTS, parameters
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import quote, simulate
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.single_opportunity import horizons, subsets, summarize_days

OUTPUT = HOME / "single-opportunity-177"
PLAN = OUTPUT.with_suffix(".json")
KEY = "5db07e07d9cd5839900f2f3f27faccc0296ce7e8d840be9499bc3ab11e0d3f0d"
SPEC = read(PLAN)["design"]
DATA = {}
LENGTHS = np.array(SPEC["持有小时"], dtype=np.int64)
SHIFT = SPEC["时区"]
GOAL = SPEC["日目标"]
INITIAL = SPEC["本金"]


def cfg(env, lev):
    return parameters(env, lev, 3, SPEC["维持率"], SPEC["保护"])


def execute(args, settings, a, b):
    state = np.array([INITIAL, INITIAL, 0.0, INITIAL, 0.0])
    days = np.zeros((1, 17))
    days[:, 11] = np.inf
    flag, t, minute = simulate(*args, settings, a, b, state, (args[0][a] + SHIFT) // 86400, days)
    return flag, t, minute, days[0], state


def verify_day(key, settings, array, status, flags):
    args = INPUTS[int(settings[8]), 0, key]
    clock = args[0]
    anchors = np.flatnonzero((clock + SHIFT) % 86400 == 0)
    selected = np.zeros_like(args[6])
    enabled = np.zeros_like(args[7])
    checks = []
    for offset, a in enumerate(anchors[5:-2:23]):
        h = a + offset % 23
        slot = offset % len(LENGTHS)
        good = status[h, :, :, slot] == 0
        indices = np.argwhere(good)
        if not len(indices):
            continue
        if offset % 3 == 0:
            i, j = np.unravel_index(np.where(good, array[h, :, :, slot], -np.inf).argmax(), good.shape)
        elif offset % 3 == 1:
            i, j = np.unravel_index(np.where(good, array[h, :, :, slot], np.inf).argmin(), good.shape)
        else:
            i, j = indices[offset % len(indices)]
        end = min(a + 24, h + LENGTHS[slot], next(stop for begin, stop in args[1] if begin <= h < stop))
        selected[h:end, 0] = (2 * j - 1) * (i + 1)
        enabled[h, i] = 1.0
        error, _, _, ledger, state = execute((*args[:6], selected, enabled), settings, a, a + 24)
        enabled[h, i] = 0.0
        selected[h:end, 0] = 0
        require(
            not error and ledger[5] == 1 and abs(ledger[13] - array[h, i, j, slot]) < 1e-7,
            "单笔结算不能独立复现",
        )
        mode = int(ledger[8] > 0) + 2 * int(ledger[12] == 1) + 4 * int(ledger[12] == -1)
        require(
            flags[h, i, j, slot] == mode and abs(state[0] - INITIAL - ledger[13]) < 1e-7, "退出或余额有误"
        )
        checks.append([int(clock[h]), int(i), int(j), int(slot), *ledger])
    return checks


def block_path(job):
    env, lev, key = job
    return OUTPUT / "labels" / f"{env}-{lev}-{key[0]}-{key[1]}.npz"


def evaluate(job):
    env, lev, key = job
    settings = cfg(env, lev)
    s = DATA[key]
    base = INPUTS[int(settings[8]), 0, key]
    values, status, flags = horizons(*base[:6], s["blocked"], settings, LENGTHS, 0, len(base[0]))
    tests = verify_day(key, settings, values, status, flags)
    path = block_path(job)
    if path.exists():
        with np.load(path, allow_pickle=False) as reference:
            for field, value in zip(
                ("values", "status", "flags", "checks"), (values, status, flags, np.array(tests)), strict=True
            ):
                np.testing.assert_array_equal(reference[field], value)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, values=values, status=status, flags=flags, checks=np.array(tests))
    return str(path.relative_to(OUTPUT)), digest(path), len(tests)


def daily(profile):
    env, lev, alt = profile
    keys = (*YEARS[1:4], (2026, alt))
    stamp = CONFIGS[alt]
    left = np.flatnonzero((stamp + SHIFT) % 86400 == 0)[0]
    right = left + (len(stamp) - left) // 24 * 24

    def data(name):
        return np.concatenate([DATA[k][name] for k in keys])[left:right]

    sources = [block_path((env, lev, k)) for k in keys]

    def labels(name):
        samples = []
        for f in sources:
            with np.load(f, allow_pickle=False) as block:
                samples.append(block[name])
        return np.concatenate(samples)[left:right]

    values = labels("values")
    status = labels("status")
    selector = data(f"selected-{int(cfg(env, lev)[8])}-0")
    symbols = data("symbols")
    groups = subsets(selector, data("weights"), symbols, SPEC["排除"], SPEC["门槛"])
    total, winners = summarize_days(values, status, groups, GOAL)
    evidence = []
    for i, row in enumerate(total):
        a = left + i * 24
        start = stamp[a]
        if alt and start + 86400 <= DATA[(2026, alt)]["clock"][0]:
            continue
        mask = winners[i * 24 : i * 24 + 24]
        contracts = symbols[i * 24 : i * 24 + 24]
        for j, summary in enumerate(row):
            names = set(contracts[mask[:, j, :]].tolist())
            example = ""
            if summary[8] >= 0:
                h, col, direction, expiry = np.unravel_index(
                    int(summary[8]), (24, values.shape[1], 2, len(LENGTHS))
                )
                example = f"{h}|{contracts[h, col]}|{2 * direction - 1}|{LENGTHS[expiry]}"
            evidence.append([*profile, start, j, *summary[:8], len(names), example])
    return evidence


def shock():
    t = SPEC["风险时点"]
    start = (t + SHIFT) // 86400 * 86400 - SHIFT
    key = next(k for k in YEARS[1:] if k[1] == 0 and DATA[k]["clock"][0] <= start <= DATA[k]["clock"][-1])
    base = INPUTS[15, 0, key]
    clock = base[0]
    a = int(np.searchsorted(clock, start))
    h = a + (t - start) // 3600
    minute = (t - clock[h]) // 60
    require(t == clock[h] + minute * 60, "风险事件时点错位")
    route = HOME / "exposure-regime-176" / "outcomes.npz"
    with np.load(route, allow_pickle=False) as data:
        index = np.flatnonzero(data["clock"][0] == start)[0]
        scheduler = data["levels"][0]
        primary = scheduler[4, index].tolist()
        fixed = scheduler[9, index].tolist()
        require(primary[1] == fixed[1], "敞口对照不一致")
        signals = data["signals"][0, index].tolist()
        ranks = data["ranks"][0, index].tolist()
    path = []
    active = base[6][h]
    names = []
    for value in active:
        if not value:
            continue
        j = abs(int(value)) - 1
        names.append(
            {
                "symbol": DATA[key]["symbols"][h, j],
                "direction": int(np.sign(value)),
                "before": base[5][h, minute - 1, j].tolist(),
                "event": base[5][h, minute, j].tolist(),
                "next": base[5][h, minute + 1, j].tolist(),
                "trade": base[4][h, minute, j].tolist(),
            }
        )
    for leverage in (1, 2, 3, 5):
        params = cfg(0, leverage)
        params[2] = cfg(0, primary[1])[2]
        if params[2] > leverage:
            continue
        previous = np.zeros(17)
        trace = []
        for b in range(a + 1, h + 2):
            code, hour, m, ledger, _ = execute(base, params, a, b)
            current = b - 1
            moved = []
            if ledger[5] > previous[5]:
                for val in base[6][current]:
                    if not val:
                        continue
                    j = abs(int(val)) - 1
                    price, _ = quote(
                        base[4][current, 15, j], np.sign(val), base[3][current, j, 4], params[11]
                    )
                    moved.append([DATA[key]["symbols"][current, j], int(np.sign(val)), float(price)])
            trace.append(
                [
                    int(clock[current]),
                    int(code),
                    int(clock[hour] + 60 * m) if code else None,
                    float(ledger[5]),
                    float(ledger[6]),
                    float(ledger[7]),
                    float(ledger[3]),
                    float(ledger[4]),
                    float(ledger[11]) if np.isfinite(ledger[11]) else None,
                    moved,
                ]
            )
            previous = ledger
            if code:
                break
        path.append({"leverage": leverage, "trace": trace})
    fixed_path = next(v for v in path if v["leverage"] == fixed[0])["trace"][-1]
    require(fixed_path[1:3] == [1, t], "暴露相同的风险案例未复现")
    return {
        "event": t,
        "start": int(start),
        "primary": primary,
        "fixed": fixed,
        "signals": signals,
        "ranks": ranks,
        "symbols": names,
        "tests": path,
    }


def main(workers):
    begin = time.monotonic()
    provenance = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in provenance.items()), "输入变化")
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/single_opportunity.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(meta[k] == old[k] for k in meta)
            and all(digest(OUTPUT / k) == v for k, v in (old["files"] | old["labels"]).items()),
            "证据变化",
        )
        print("已复核")
        return
    DATA.update(load_verified(provenance[str(CACHE / "proof.json")], 4))
    (OUTPUT / "labels").mkdir(exist_ok=True, parents=True)
    frozen(OUTPUT / "event.json", shock())
    config = cfg(0, 3)
    key = YEARS[1]
    horizons(*INPUTS[15, 0, key][:6], DATA[key]["blocked"], config, LENGTHS, 0, 2)
    jobs = [(e, l, k) for e in SPEC["环境"] for l in SPEC["倍数"] for k in YEARS[1:]]
    cutoff = time.monotonic()
    print("完成风险事件核对", len(jobs), cutoff - begin, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        labels = list(pool.map(evaluate, jobs))
    assembled = time.monotonic()
    require(sum(v[2] for v in labels) >= 24, "独立核验不足")
    print("单笔路径已验证", sum(v[2] for v in labels), assembled - cutoff, flush=True)
    configs = [(e, l, a) for e in SPEC["环境"] for l in SPEC["倍数"] for a in (0, 1)]
    with ProcessPoolExecutor(max_workers=min(6, workers), mp_context=get_context("fork")) as pool:
        blocks = list(pool.map(daily, configs))
    head = [
        "环境",
        "倍数",
        "名单",
        "日期",
        "组别",
        "考察",
        "未成交",
        "结清",
        "强平",
        "缺价",
        "未平",
        "达标路径",
        "最高净额",
        "达标币数",
        "时刻币种方向时长",
    ]
    rows = [r for block in blocks for r in block]
    require(all(len(r) == len(head) for r in rows), "每日核验字段缺失")
    write_csv(OUTPUT / "daily.csv", head, rows)
    files = {k: digest(OUTPUT / k) for k in ("daily.csv", "event.json")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "labels": {f: h for f, h, _ in labels},
            "rows": len(rows),
            "checked": sum(n for _, _, n in labels),
            "prepare": cutoff - begin,
            "compute": assembled - cutoff,
            "aggregate": time.monotonic() - assembled,
        },
    )
    print("逐日机会", len(rows), time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
