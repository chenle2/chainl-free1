from __future__ import annotations

import csv
import time
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np
from pilot_fill_attribution import Market
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_opposing_pressure import OUTPUT as ORIGINAL
from pressure_audit import HOME, tab

from sim.conflict_accounting import compare_entries, reconstruct
from sim.feedback import require
from sim.fill_attribution import allocate_fills
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "conflict-accounting-223"
PLAN = OUTPUT.with_suffix(".json")
KEY = "0183a8f247dfaf52da3d3c79896c7a38eac6dc7d4dc0048cb21f71401067693c"
SPEC = read(PLAN)["design"]


def actions(modes):
    book = defaultdict(dict)
    with (ORIGINAL / "signals.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mode = int(row["模式"])
            flag = int(row["状态"])
            if mode not in modes or flag not in (1, 2):
                continue
            e = int(row["环境"])
            b = int(row["剔除"])
            year = int(row["年份"])
            a = int(row["名单"])
            at = int(row["时点"]) + SPEC["入场"][e] * 60
            index = (at, row["合约"], int(row["方向"]))
            for alt in (0, 1) if year < 2026 else (a,):
                current = book[e, b, mode, alt]
                require(index not in current, "重复预警")
                current[index] = flag
    return book


def main():
    now = time.monotonic()
    inputs = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in inputs.items()), "实验资料差异")
    proof = OUTPUT / "proof.json"
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/conflict_accounting.py")),
    }
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果差异",
        )
        return
    tolerance = SPEC["容差"]
    modes = {m for pair in SPEC["比较"] for m in pair}
    blocks = load_verified(inputs[str(CACHE / "proof.json")], 4)
    views = [Market(blocks, i) for i in range(2)]
    warnings = actions(modes)
    index = {
        (r.环境, r.剔除, r.模式, r.名单): r
        for r in tab(ORIGINAL / "accounts.csv").itertuples()
        if r.起始月 == "全程"
    }
    holdings = {}
    missing = []
    with (
        np.load(ORIGINAL / "samples.npz", allow_pickle=False) as z,
        np.load(ORIGINAL / "trades.npz", allow_pickle=False) as traces,
    ):
        days = z["ledger"]
        for n, job in enumerate(z["jobs"]):
            e, b, mode, alt = key = tuple(map(int, job))
            if mode not in modes:
                continue
            r = index[key]
            if r.状态:
                missing.append([*key, r.状态, r.失败时点])
                continue
            market = views[alt]
            orders = traces["-".join(map(str, key))]
            pieces = allocate_fills(
                orders, days[n], r.已结余额, market.asset, market.fees, market.prior, SPEC, 0
            )
            holdings[key] = reconstruct(orders, pieces, market.asset, tolerance)
            if mode:
                require(not (set(holdings[key]) & warnings[key].keys()), "禁止方向仍有新单")
    prep = time.monotonic()
    rows = []
    trades = []
    totals = []
    for e in range(2):
        for b in range(2):
            for alt in range(2):
                change = {}
                for i, j in SPEC["比较"]:
                    left = (e, b, i, alt)
                    right = (e, b, j, alt)
                    if left not in holdings or right not in holdings:
                        continue
                    prefix = [e, b, alt, i, j]
                    effects, entries = compare_entries(
                        holdings[left], holdings[right], warnings[right], tolerance
                    )
                    rows.extend([*prefix, *v] for v in effects)
                    trades.extend([*prefix, *v] for v in entries)
                    net = fsum(v[-1] for v in effects)
                    require(
                        abs(net - index[right].已结余额 + index[left].已结余额) < tolerance,
                        "逐笔变化与账户结果不符",
                    )
                    change[i, j] = net
                    totals.append(
                        [
                            *prefix,
                            len(holdings[left]),
                            len(holdings[right]),
                            net,
                            net / (24 * index[left].结清天数),
                        ]
                    )
                if {(0, 1), (0, 2), (2, 1)} <= change.keys():
                    require(abs(change[0, 1] - change[0, 2] - change[2, 1]) < tolerance, "两个动作的增量不符")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    partition = ["环境", "剔除", "名单", "原组", "新组"]
    pnl = ["毛额差", "手续费差", "资金费差", "净额差"]
    write_csv(OUTPUT / "totals.csv", partition + ["原笔数", "新笔数", "净额差", "每小时差"], totals)
    write_csv(
        OUTPUT / "effects.csv", partition + ["归因", "笔数", "改善", "恶化", "正向", "负向", *pnl], rows
    )
    write_csv(
        OUTPUT / "positions.csv",
        partition
        + [
            "开仓",
            "合约",
            "方向",
            "归因",
            "拦截",
            "匹配数量",
            "原数量",
            "新数量",
            "原始减仓",
            "新减仓",
            "原退出",
            "新退出",
            *pnl,
        ],
        trades,
    )
    files = {k: digest(OUTPUT / k) for k in ("totals.csv", "effects.csv", "positions.csv")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "missing": missing,
            "accounts": len(holdings),
            "records": len(trades),
            "prep": prep - now,
            "elapsed": time.monotonic() - now,
        },
    )
    print("核对", len(holdings), len(missing), len(trades), time.monotonic() - now)


if __name__ == "__main__":
    main()
