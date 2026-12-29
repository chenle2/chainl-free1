from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_overnight import OUTPUT as PRIOR
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.holding_ledger import audit
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "holding-ledger-208"
PLAN = OUTPUT.with_suffix(".json")
KEY = "99e510b2aad37cf1a12f12881b122c6832aa40a8184dd6fda4a43998e54836b5"
SPEC = read(PLAN)["design"]
RAW = {}
LEDGERS = {}
DATA = {}
HOURS = {}


def setup():
    DATA.update(load_verified(read(PLAN)["inputs"][str(CACHE / "proof.json")], 4))
    for alt in (0, 1):
        mapping = {}
        for k in ((2023, 0), (2024, 0), (2025, 0), (2026, alt)):
            block = DATA[k]
            for month, (a, b) in enumerate(block["ranges"]):
                for i in range(a, b):
                    mapping[int(block["clock"][i]) // 3600] = (k, i, month)
        HOURS[alt] = mapping
    with (
        np.load(PRIOR / "fills.npz", allow_pickle=False) as fills,
        np.load(PRIOR / "days.npz", allow_pickle=False) as days,
    ):
        values = days["ledger"]
        for i, (env, mm, ban, number, policy) in enumerate(days["jobs"]):
            for alt in (0, 1):
                job = int(env), float(mm), int(ban), int(number), int(policy), alt
                name = "-".join(map(str, job))
                RAW[job] = fills[name]
                LEDGERS[job] = values[i, alt]
    require(len(RAW) == 128, "交易记录不全")


def replay(job):
    hour_index = HOURS[job[-1]]

    def reference(stamp, column):
        key, h, m = hour_index[stamp // 3600]
        asset = DATA[key]["symbols"][h, column]
        k, i, _ = hour_index[(stamp - 60) // 3600]
        slot = DATA[k]
        px = (
            slot["tape"][i, ((stamp - 60) // 60) % 60, column, 0]
            if slot["symbols"][i, column] == asset
            else np.nan
        )
        return str(asset), float(DATA[key]["lots"][m, 0, column]), float(px)

    def funding(first, end, column, asset):
        for moment in range(first, end + 1):
            key, i, _ = hour_index[moment]
            tape = DATA[key]
            require(tape["symbols"][i, column] == asset, "跨月持仓标的变化")
            rate = tape["market"][i, column, 2]
            if rate:
                yield moment * 3600, float(rate)

    def variation(position, end):
        k, a, _ = hour_index[position.start // 3600]
        k2, b, _ = hour_index[end // 3600]
        require(k == k2, "持仓跨越预设强制切换日")
        path = DATA[k]["mark"][a : b + 1, :, position.col, 3].reshape(-1)
        start = position.start // 60 % 60
        stop = (b - a) * 60 + end // 60 % 60
        path = path[start:stop]
        if not len(path):
            return None, None
        require((np.isfinite(path) & (path > 0)).all(), "持仓分钟缺价")
        lo, hi = float(path.min()), float(path.max())
        if position.quantity < 0:
            return 1 - lo / position.entry, 1 - hi / position.entry
        return hi / position.entry - 1, lo / position.entry - 1

    completed = audit(RAW[job], LEDGERS[job], reference, funding, variation, SPEC)
    return [[*job, *r] for r in completed]


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "核算来源变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/holding_ledger.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "归档变化",
        )
        return
    setup()
    jobs = sorted(RAW)
    replay(jobs[0])
    print("首账户核平", len(jobs), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(replay, jobs))
    rows = [r for part in results for r in part]
    labels = [
        "环境",
        "维护率",
        "剔除",
        "候选",
        "隔夜规则",
        "名单",
        "入场",
        "结束",
        "合约",
        "方向",
        "数量",
        "入场价",
        "出场价",
        "名义金额",
        "退出笔数",
        "原因",
        "跨日",
        "分钟",
        "方向变动",
        "入场差额",
        "出场差额",
        "毛额",
        "手续费",
        "资金费",
        "净额",
        "最大顺向",
        "最大不利",
        "浮盈回吐",
        "会计归因",
    ]
    require(
        all(len(r) == len(labels) for r in rows)
        and len(rows) == sum(int((v[:, 6] == 0).sum()) for v in RAW.values()),
        "逐笔覆盖差异",
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "holdings.csv", labels, rows)
    frozen(
        proof,
        {
            **meta,
            "files": {"holdings.csv": digest(OUTPUT / "holdings.csv")},
            "accounts": len(jobs),
            "fills": sum(len(v) for v in RAW.values()),
            "positions": len(rows),
            "elapsed": time.monotonic() - start,
        },
    )
    print("全部持仓核对", len(rows), time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
