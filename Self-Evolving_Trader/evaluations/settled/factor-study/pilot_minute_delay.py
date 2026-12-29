from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_exit_reserve import (
    BLOCKS,
    CACHE,
    CAL,
    CONFIGS,
    HEAD,
    INPUTS,
    ROLL,
    config,
    prepare,
)
from pilot_exit_reserve import OUTPUT as BASE
from pilot_leveraged_calendar import one, summarize
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.minute_delay import simultaneous
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "execution-minutes-190"
PLAN = OUTPUT.with_suffix(".json")
KEY = "36789da74446b5c09304b5ec124bbdea7528d338216ef272c188e266c3983bc8"
SPEC = read(PLAN)["design"]
CONTROL = {}
MONTH = {}


def inputs():
    prepare(read(PLAN)["inputs"][str(CACHE / "proof.json")])
    with np.load(BASE / "windows.npz", allow_pickle=False) as archive:
        matrix = archive["grid"]
        np.testing.assert_array_equal(archive["starts"], np.array([r[:2] for r in ROLL]))
        for i, job in enumerate(archive["jobs"]):
            CONTROL[tuple(job)] = matrix[i]
    for r in tab(BASE / "months.csv").itertuples():
        MONTH[r.环境, r.维护率, r.配置, r.清仓阈值, r.剔除, r.名单, r.月份] = r


def compare(job, slot, settings):
    _, _, _, _, _, mode = job
    rows = []
    histories = []
    for alt, label, a, b, spans in CAL:
        flag, fail, ledger, state = one((a, b), alt, slot, settings, spans)
        record = summarize(CONFIGS[alt][a], ledger, state, flag, fail)
        if not mode:
            known = MONTH[(*job[:5], alt, label)]
            require(
                flag == known.状态
                and record[8] == known.达标天数
                and (flag or abs(record[5] - known.结算收益) < 1e-6),
                "控制月差异",
            )
        rows.append([*job, alt, label, *record])
        histories.append(np.pad(ledger, ((0, 31 - len(ledger)), (0, 0)), constant_values=np.nan))
    result = np.empty((len(ROLL), len(COLS)))
    for k, (_, alt, a, b, spans) in enumerate(ROLL):
        flag, fail, ledger, state = one((a, b), alt, slot, settings, spans)
        result[k] = summary(ledger, flag, fail, state[4])
    if not mode:
        np.testing.assert_array_equal(result, CONTROL[job[:-1]])
    return rows, np.stack(histories), result


def run(job):
    e, mm, pair, limit, ban, lag = job
    cfg = config(e, mm, pair, limit)[0]
    delay = int(cfg[8])
    cfg[8] = delay + lag
    for key in BLOCKS:
        INPUTS[delay + lag, 190, key] = INPUTS[delay, 10 if ban else 0, key]
    return compare(job, 190, cfg)


def quote_summary():
    rows = []
    archive = {}
    for e in SPEC["环境"]:
        cfg = config(e, 0.05, SPEC["主配置"], SPEC["主退出"])[0]
        for key in BLOCKS:
            base = INPUTS[int(cfg[8]), 0, key]
            for lag in SPEC["延后"]:
                result = simultaneous(*base, cfg, lag)
                archive[f"{e}-{key[0]}-{key[1]}-{lag}"] = result
                filled = result[:, 4] > 0
                new = result[:, 6] > 0
                comparable = result[:, 8] > 0
                if lag == 0:
                    require(
                        (result[:, 4] == result[:, 6]).all()
                        and np.allclose(result[:, 9], 0)
                        and np.array_equal(filled, comparable),
                        "同价对照变化",
                    )
                freq = (~filled & new).sum()
                impact = result[comparable, 9]
                rows.append(
                    [
                        e,
                        *key,
                        lag,
                        len(result),
                        int(filled.sum()),
                        int(new.sum()),
                        int(comparable.sum()),
                        freq,
                        (filled & ~new).sum(),
                        (impact > 1e-9).sum(),
                        impact.sum(),
                        float(np.median(impact)) if len(impact) else None,
                        (result[:, 5] * result[:, 8]).sum(),
                    ]
                )
    write_csv(
        OUTPUT / "quotes.csv",
        [
            "环境",
            "年份",
            "名单",
            "延后",
            "原意向",
            "原可成交",
            "新可成交",
            "配对数",
            "新增",
            "错过",
            "改善次数",
            "开仓报价影响",
            "中位数",
            "参考名义额",
        ],
        rows,
    )
    np.savez_compressed(OUTPUT / "quotes.npz", **archive)


def jobs():
    return [
        (e, m, i, t, b, d)
        for e in SPEC["环境"]
        for m in SPEC["维护率"]
        for i in SPEC["配置"]
        for t in SPEC["退出"]
        for b in (0, 1)
        if (not b or (m == 0.05 and i == SPEC["主配置"]))
        for d in SPEC["延后"]
        if (m == 0.05 and i == SPEC["主配置"]) or d in (0, SPEC["主延后"])
    ]


def save_results(where, jobs, runs, first, collected, periods, fields):
    starts = np.array([r[:2] for r in periods], dtype=np.int64)
    grid = np.stack([v[2] for v in runs])
    require(
        starts.shape == (grid.shape[1], 2) and grid.shape[1] > 0 and grid.shape[0] == len(jobs),
        "窗口索引和明细不匹配",
    )
    require(
        len(np.unique(starts, axis=0)) == len(starts) and len(set(jobs)) == len(jobs), "窗口或配置出现重复"
    )
    rows = [r for v in runs for r in v[0]]
    header = ["环境", "维护率", "配置", "退出线", "排除", "方案", "名单", "月份"] + fields
    daily = np.concatenate([v[1] for v in runs])
    require(len(rows) == len(daily) and all(len(r) == len(header) for r in rows), "逐日与月汇总长度有误")
    where.mkdir(exist_ok=True, parents=True)
    write_csv(where / "months.csv", header, rows)
    np.savez_compressed(where / "windows.npz", grid=grid, jobs=np.array(jobs), starts=starts)
    np.savez_compressed(where / "daily.npz", ledger=daily)
    files = {f: digest(where / f) for f in ("months.csv", "windows.npz", "daily.npz")}
    return {
        "files": files,
        "jobs": len(jobs),
        "periods": len(starts),
        "passed": int(grid[:, :, -1].sum()),
        "prep": collected - first,
        "work": time.monotonic() - collected,
    }


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/minute_delay.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "归档变化",
        )
        return
    inputs()
    cases = jobs()
    run(cases[0])
    prepared = time.monotonic()
    print("延迟案例", len(cases), prepared - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(run, cases))
    data = save_results(OUTPUT, cases, results, begin, prepared, ROLL, HEAD)
    quote_summary()
    for file in ["quotes.csv", "quotes.npz"]:
        data["files"][file] = digest(OUTPUT / file)
    frozen(proof, {**data, **meta, "elapsed": time.monotonic() - begin})
    print("延迟回放", data["passed"], time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
