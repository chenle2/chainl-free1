from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import SPEC as RULE
from pilot_exit_reserve import config
from pilot_leveraged_calendar import INPUTS, routing
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_sequence import DATA, portion, prepare, settings
from pilot_shadow_reserve import OUTPUT as PRIOR
from pressure_audit import HOME

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.calendar_windows import pieces
from sim.continuous_cash import run_section
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.slot_cost import without

OUTPUT = HOME / "prehistory-cash-196"
PLAN = OUTPUT.with_suffix(".json")
KEY = "e4b6d06f854e335c55378256aaf42282f311eefc5603a12fb547c7e7d6b75c49"
SPEC = read(PLAN)["design"]
SOURCES = {}


def build():
    load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 4)
    prepare()
    for env in SPEC["环境"]:
        cfg = config(env, SPEC["维护率"], SPEC["配置"], SPEC["退出"])[0]
        delay = int(cfg[8])
        for key in ((2022, 0), (2023, 0)):
            args = portion(key, 0, 12)
            options = settings((2, 24, delay, 0, 1))
            full = routing(key, options, args[6], np.ones_like(args[6]))
            labels = DATA[key].symbols
            if key == (2023, 0):
                for old, current in zip(INPUTS[delay, 0, key], full, strict=True):
                    for j in range(0, len(old), 144):
                        np.testing.assert_array_equal(old[j : j + 144], current[j : j + 144])
            for excluded in (0, 1):
                before = full[6] if not excluded else without(full[6], labels, "PIPPINUSDT")
                observed = predicted_depth(full[0], full[1], full[4], labels, full[2], before, RULE)
                filtered, permit, _ = boundary_plan(before, full[7], observed, cfg[0] * cfg[2], 5)
                SOURCES[env, key, excluded] = (*full[:6], filtered, permit)


def evaluate():
    keys = [(2022, 0), (2023, 0)]
    lengths = [len(DATA[k].clock) for k in keys]
    times = np.concatenate([DATA[k].clock for k in keys])
    require((np.diff(times) == 3600).all(), "年界小时错误")
    n = SPEC["提前天数"]
    after = SPEC["重验天数"]
    stamps = SPEC["起点"] + np.arange(-n, after) * 86400
    results = []
    reference = {}
    with np.load(PRIOR / "reference.npz", allow_pickle=False) as prior:
        np.testing.assert_array_equal(prior["0-dates"][:after], stamps[n:])
        for excluded in (0, 1):
            values = np.full((len(stamps), 2), np.nan)
            for env in SPEC["环境"]:
                cfg = config(env, SPEC["维护率"], SPEC["配置"], SPEC["退出"])[0]
                for i, day in enumerate(stamps):
                    a = int(np.searchsorted(times, day))
                    require(times[a] == day and times[a + 23] + 3600 == day + 86400, "交易日时间有缺口")
                    origin = (day + SPEC["时区"]) // 86400
                    ledger = np.zeros((1, 17))
                    ledger[0, 11] = np.inf
                    state = np.array([80.0, 80.0, 0.0, 80.0, 0.0])
                    for j, left, right in pieces(lengths, a, a + 24):
                        data = SOURCES[env, keys[j], excluded]
                        flag, h, m = run_section(*data, cfg, left, right, state, origin, ledger, 1, 4.0)
                        if flag:
                            break
                    missing = int(data[0][h] + m * 60) if flag else None
                    if not flag:
                        require(abs(ledger[0, 1] - SPEC["资金"] - ledger[0, 13]) < 1e-7, "固定参考金额异常")
                        values[i, env] = ledger[0, 13]
                    results.append(
                        [
                            env,
                            excluded,
                            int(day),
                            int(i < n),
                            flag,
                            missing,
                            ledger[0, 5],
                            ledger[0, 13] if not flag else None,
                        ]
                    )
            np.testing.assert_allclose(
                values[n:], prior[f"0-{excluded}-reference"][:after], atol=1e-7, rtol=0, equal_nan=True
            )
            reference[f"prefix-{excluded}"] = values[:n]
    return results, stamps[:n], reference


def main():
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "来源变化"
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if proof.exists():
        known = read(proof)
        require(
            all(known[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in known["files"].items()),
            "记录变化",
        )
        return
    build()
    ready = time.monotonic()
    rows, stamps, matrices = evaluate()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(
        OUTPUT / "verify.csv",
        ["环境", "剔除", "日期", "用于预热", "状态", "失败时点", "成交", "参考净额"],
        rows,
    )
    np.savez_compressed(OUTPUT / "warmup.npz", time=stamps, **matrices)
    files = {f: digest(OUTPUT / f) for f in ("verify.csv", "warmup.npz")}
    frozen(proof, {**meta, "files": files, "prepare": ready - t, "elapsed": time.monotonic() - t})
    print("前期", len(stamps), "每日核对", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main()
