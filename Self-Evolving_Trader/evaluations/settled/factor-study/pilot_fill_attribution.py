from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pilot_fill_recheck import OUTPUT as PRIOR
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.fill_attribution import allocate_fills
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "fill-attribution-219"
PLAN = OUTPUT.with_suffix(".json")
KEY = "10c26badb348d427e3a091e17fbe70660962b006cad8ee673846fb873c5fc1f1"
SPEC = read(PLAN)["design"]


class Market:
    def __init__(self, blocks, alt):
        self.blocks = blocks
        self.index = {}
        for key in ((2023, 0), (2024, 0), (2025, 0), (2026, alt)):
            d = blocks[key]
            for month, (a, b) in enumerate(d["ranges"]):
                for h in range(a, b):
                    self.index[d["clock"][h] // 3600] = (key, h, month)

    def asset(self, stamp, col):
        key, h, month = self.index[stamp // 3600]
        stock = self.blocks[key]
        return str(stock["symbols"][h, col]), float(stock["lots"][month, 0, col])

    def fees(self, begin, end, col, name):
        for hour in range(begin, end + 1):
            key, h, _ = self.index[hour]
            stock = self.blocks[key]
            require(stock["symbols"][h, col] == name, "资金费对应有误")
            amount = stock["market"][h, col, 2]
            if amount:
                yield int(hour * 3600), float(amount)

    def prior(self, stamp, col, name):
        key, h, _ = self.index[stamp // 3600]
        minute = stamp // 60 % 60
        stock = self.blocks[key]
        require(minute >= 15 and stock["symbols"][h, col] == name, "报价时点有误")
        history = stock["tape"][h, minute - 15 : minute, col]
        price = float(history[-1, 0])
        a, b = history[:, 3:5].sum(0)
        return price if np.isfinite(price) and price > 0 else None, float((b - a) / (a + b)) if np.isfinite(
            a + b
        ) and a + b > 0 else None


def main():
    t = time.monotonic()
    inputs = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in inputs.items()), "核对输入变化")
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/fill_attribution.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == h for f, h in old["files"].items()),
            "归档变更",
        )
        return
    blocks = load_verified(inputs[str(CACHE / "proof.json")], 4)
    views = [Market(blocks, i) for i in (0, 1)]
    index = {}
    for r in tab(PRIOR / "accounts.csv").itertuples():
        if r.起始月 != "全程":
            continue
        index[r.环境, r.维护率, r.剔除, r.候选, r.隔夜规则, r.复投, r.补单, r.名单] = r
    details = []
    rows = []
    missing = []
    with (
        np.load(PRIOR / "examples.npz", allow_pickle=False) as z,
        np.load(PRIOR / "fills.npz", allow_pickle=False) as archive,
    ):
        states = z["ledger"]
        ids = {tuple(row): i for i, row in enumerate(z["jobs"])}
        for label in archive.files:
            e, m, b, n, o, f, rule, alt = map(float, label.split("-"))
            key = (e, m, b, n, o, f, rule, alt)
            source = index[key]
            atom = [int(e), int(b), int(alt), int(rule)]
            if source.状态:
                missing.append([*atom, source.状态, source.失败时点, source.结清天数])
                continue
            book = views[int(alt)]
            ordered = allocate_fills(
                archive[label],
                states[ids[key]],
                source.已结余额,
                book.asset,
                book.fees,
                book.prior,
                SPEC,
                int(rule),
            )
            partial = [r for r in ordered if r[5] == 5]
            late = [r for r in ordered if r[5] == 6]
            first = [r for r in ordered if r[5] == 0]
            net = source.整段净额
            component = sum(v[-2] for v in partial)
            additional = sum(v[-2] for v in late)
            direct = component + additional
            require(abs(source.后续金额 - sum(r[9] for r in partial + late)) < 1e-6, "补入金额不符")
            original = index[e, m, b, n, o, f, SPEC["原始"], alt]
            control = index[e, m, b, n, o, f, SPEC["预算对照"], alt]
            compare = net - original.整段净额 if not original.状态 else None
            cap = net - control.整段净额 if not control.状态 else None
            residual = cap - direct if cap is not None else None
            rows.append(
                [
                    *atom,
                    len(first),
                    len(partial),
                    len(late),
                    net,
                    sum(r[-2] for r in first),
                    component,
                    additional,
                    compare,
                    cap,
                    residual,
                ]
            )
            details.extend([*atom, *r] for r in ordered)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    prefix = ["环境", "剔除", "名单", "补单"]
    columns = [
        "首次开仓",
        "该次成交",
        "退出",
        "合约",
        "方向",
        "标签",
        "延后",
        "数量",
        "成交价",
        "名义金额",
        "初始金额",
        "原目标",
        "首次占比",
        "保护",
        "追加前变动",
        "最近主动",
        "毛额",
        "费用",
        "资金费",
        "净额",
        "总净额",
    ]
    require(
        len(missing) + len(rows) == 48 and all(len(r) == len(prefix) + len(columns) for r in details),
        "完整账户或字段遗漏",
    )
    write_csv(
        OUTPUT / "components.csv",
        prefix
        + [
            "初始笔数",
            "补入笔数",
            "迟到笔数",
            "整段净额",
            "首单净额",
            "补量净额",
            "迟到净额",
            "相对原始",
            "相对首笔限额",
            "其余变化",
        ],
        rows,
    )
    write_csv(OUTPUT / "allocations.csv", prefix + columns, details)
    write_csv(OUTPUT / "missing.csv", prefix + ["状态", "时间", "已结天数"], missing)
    files = {k: digest(OUTPUT / k) for k in ("components.csv", "allocations.csv", "missing.csv")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "entries": len(details),
            "complete": len(rows),
            "missing": len(missing),
            "runtime": time.monotonic() - t,
        },
    )
    print("成交分量", len(details), len(rows), len(missing), time.monotonic() - t)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数错误")
    main()
