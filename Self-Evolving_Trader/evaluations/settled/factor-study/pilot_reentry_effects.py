from __future__ import annotations

import time
from math import fsum
from pathlib import Path

import numpy as np
from pilot_fill_attribution import OUTPUT as PRIOR
from pilot_fill_attribution import Market
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_reentry_budget import OUTPUT as SOURCE
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "reentry-effects-235"
PLAN = OUTPUT.with_suffix(".json")
KEY = "3bff60e2ed1affb62c89a51dfc2360981e629b2ffa78b662a493dd4c9218b240"
SPEC = read(PLAN)["design"]


def orders(ledger, view):
    result = {}
    for trade in ledger:
        if trade[6] != 0:
            continue
        stamp = int(trade[0])
        name, _ = view.asset(stamp, int(trade[1]))
        key = (stamp, name, int(np.sign(trade[2])))
        require(key not in result, "同向首单重复")
        result[key] = (abs(float(trade[2])), float(trade[3]))
    return result


def main():
    start = time.monotonic()
    model = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in model.items()), "输入版本变动")
    meta = {"script": digest(Path(__file__)), "plan": KEY}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        out = read(proof)
        require(
            all(out[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in out["files"].items()),
            "结果变动",
        )
        return
    blocks = load_verified(model[str(CACHE / "proof.json")], 4)
    reference = tab(PRIOR / "allocations.csv")
    index = {
        (v.环境, v.剔除, v.名单, v.模式): v
        for v in tab(SOURCE / "accounts.csv").itertuples()
        if v.起始月 == "全程"
    }
    views = [Market(blocks, i) for i in (0, 1)]
    rows = []
    records = []
    tolerance = SPEC["容差"]
    with (
        np.load(SOURCE / "trades.npz", allow_pickle=False) as trades,
        np.load(SOURCE / "actions.npz", allow_pickle=False) as actions,
    ):
        for (e, b, a, mode), candidate in index.items():
            if mode != SPEC["主项"]:
                continue
            key = (e, b, a)
            original = index[e, b, a, 0]
            require(original.状态 == candidate.状态 == 0, "主账户缺少交易依据")
            control = orders(trades[f"{e}-{b}-0-{a}"], views[a])
            name = f"{e}-{b}-{mode}-{a}"
            new = orders(trades[name], views[a])
            prior = reference[
                (reference.补单 == 0) & (reference.环境 == e) & (reference.名单 == a) & (reference.剔除 == b)
            ]
            lookup = {(int(r.首次开仓), r.合约, int(r.方向)): r for r in prior.itertuples()}
            require(
                len(lookup) == len(prior)
                and lookup.keys() == control.keys()
                and abs(prior.净额.sum() - original.整段净额) < tolerance,
                "基准持仓分摊未复现",
            )
            for k, (qty, entry) in control.items():
                item = lookup[k]
                require(
                    abs(item.成交价 - entry) < tolerance and abs(item.数量 - qty) < tolerance,
                    "原始开仓数量或单价变化",
                )
            seen = set()
            direct = []
            for sample in actions[name]:
                t, j, side = int(sample[0]), int(sample[1]), int(sample[2])
                token, _ = views[a].asset(t, j)
                slot = (t, token, side)
                requested, planned, filled = sample[6:9]
                require(
                    slot not in seen
                    and int(sample[5]) == 2
                    and sample[4] == side
                    and 0 <= t - sample[3] < 6 * 3600
                    and abs(new.get(slot, (0.0, 0.0))[0] - filled) < tolerance,
                    "重开成交与委托未核平",
                )
                seen.add(slot)
                baseline = lookup.get(slot)
                raw = baseline.数量 if baseline else 0.0
                confirm = baseline is not None and planned < requested - tolerance
                reduced = max(0.0, min(raw, requested) - filled) if confirm else 0.0
                pnl = -baseline.净额 * reduced / raw if reduced else 0.0
                direct.append(pnl)
                records.append(
                    [
                        *key,
                        t,
                        token,
                        side,
                        raw,
                        requested,
                        planned,
                        filled,
                        reduced,
                        baseline.净额 if baseline else None,
                        pnl,
                    ]
                )
            gross = candidate.整段净额 - original.整段净额
            saved = fsum(v for v in direct if v > 0)
            lost = fsum(v for v in direct if v < 0)
            effect = fsum(direct)
            residual = gross - effect
            require(abs(saved + lost + residual - gross) < tolerance, "分解净额未对齐")
            rows.append(
                [
                    *key,
                    len(direct),
                    sum(v > 0 for v in direct),
                    sum(v < 0 for v in direct),
                    saved,
                    lost,
                    effect,
                    residual,
                    gross,
                ]
            )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    head = ["环境", "剔除", "名单"]
    write_csv(
        OUTPUT / "effects.csv",
        head + ["重开机会", "减损", "减盈", "避免的亏损", "错过的盈利", "直接变化", "其余变化", "整段变化"],
        rows,
    )
    write_csv(
        OUTPUT / "positions.csv",
        head
        + [
            "时间",
            "合约",
            "方向",
            "原成交",
            "未缩量委托",
            "调整后委托",
            "新成交",
            "可比较减少量",
            "原净额",
            "相同开仓减少量贡献",
        ],
        records,
    )
    files = {k: digest(OUTPUT / k) for k in ("effects.csv", "positions.csv")}
    frozen(proof, {**meta, "files": files, "records": len(records), "elapsed": time.monotonic() - start})
    print("逐笔对照", len(records), len(rows), time.monotonic() - start)


if __name__ == "__main__":
    main()
