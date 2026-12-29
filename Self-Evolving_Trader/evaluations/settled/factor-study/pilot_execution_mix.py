from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
from pilot_current_block import (
    BEGIN,
    CLOCK,
    FIRST,
    LABELS,
    PRICES,
    ROUTES,
    build_market,
    config,
    reference,
)
from pilot_current_block import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.execution_mix import increment, schedule_capacity, switched
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import overnight, reconcile
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "fill-separation-214"
PLAN = OUTPUT.with_suffix(".json")
KEY = "bd2a17c51804b79e2db7358d5061b595dce36f4d634abeaddb4ff758716d4495"
SPEC = read(PLAN)["design"]
K = SPEC["候选"]
CAPITAL = SPEC["初始"]
STYLE = SPEC["隔夜"]
FRACTION = SPEC["复投"]
START = (date.fromisoformat(SPEC["主日期"]) - date(1970, 1, 1)).days * 86400 - 28800
CFG = [config(e, 0.05, 0, 10.1)[0] for e in range(2)]
for option in CFG:
    option[3] = FRACTION


def execute(bits, begin, initial):
    cfg = switched(*CFG, bits)
    opening = int(np.searchsorted(CLOCK, begin))
    n = (len(CLOCK) - opening) // 24
    target, allowed = ROUTES[0, K, bits & 1]
    select = target.copy()
    include = ~LABELS[0, K][-n:]
    select[opening:][~include.repeat(24)] = 0
    state = np.array([initial, initial, 0.0, initial, 0.0, initial, initial, 0.0])
    ledger = np.zeros((n, 23))
    ledger[:, 11] = np.inf
    records = np.zeros((1024, 10))
    flag, h, m = overnight(
        *PRICES[0],
        select,
        allowed,
        cfg,
        opening,
        len(CLOCK),
        state,
        (begin + 28800) // 86400,
        ledger,
        include,
        STYLE,
        records,
    )
    require(not flag, f"状态{flag} 小时{h} 分钟{m}")
    reconcile(ledger, initial, SPEC["日目标"], True)
    return ledger, records[: int(state[-1])]


def verify(env, ledger, trades, names):
    with np.load(PRIOR / "ledger.npz", allow_pickle=False) as origin:
        mask = (origin["jobs"] == [0, K, env, 1, FRACTION, STYLE, 0]).all(1)
        require(mask.sum() == 1, "不存在唯一控制")
        np.testing.assert_allclose(ledger, origin["days"][mask][0], rtol=0, atol=1e-7)
    raw = tab(PRIOR / "fills.csv")
    rows = raw[
        (raw.规则版本 == 0)
        & (raw.候选 == K)
        & (raw.环境 == env)
        & (raw.暂停策略 == 1)
        & (raw.复投 == FRACTION)
        & (raw.隔夜 == STYLE)
        & (raw.承接 == 0)
    ]
    np.testing.assert_array_equal(rows.标的.values, names[trades[:, 1].astype(int)])
    np.testing.assert_allclose(rows.iloc[:, 7].values, trades[:, 0], rtol=0, atol=0)
    np.testing.assert_allclose(rows.iloc[:, 9:].values, trades[:, 2:], rtol=0, atol=1e-7)


def offered(names):
    clock, _, lot, market, tape, _ = PRICES[0]
    for e in (0, 1):
        selected, _ = ROUTES[0, K, e]
        for h in range(FIRST, len(clock)):
            ids = selected[h][selected[h] != 0]
            for item in ids:
                j = abs(int(item)) - 1
                side = int(np.sign(item))
                ceiling = CAPITAL * CFG[e][2] / len(ids)
                yield [
                    e,
                    int(clock[h]),
                    names[j],
                    side,
                    *schedule_capacity(
                        tape[h, :, j], side, lot[0, :, j], market[h, j, 4], CFG[e], ceiling, SPEC["补足分钟"]
                    ),
                ]


def main():
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "资料发生变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/execution_mix.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "归档发生变化",
        )
        return
    changed, names = build_market()
    require(not changed, "合约单位不同")
    reference()
    verify(0, *execute(0, BEGIN, CAPITAL), names)
    verify(1, *execute(15, BEGIN, CAPITAL), names)
    regular, _ = execute(0, BEGIN, CAPITAL)
    require(not regular[-1, 21], "当日现金分解要求从空仓开始")
    initial = regular[-1, 0]
    rows = []
    results = []
    for period, begin, start in [(0, BEGIN, CAPITAL), (1, START, initial)]:
        values = []
        for bits in range(16):
            ledger, _fills = execute(bits, begin, start)
            net = float(ledger[:, 13].sum())
            single = ledger[-1]
            row = [
                net,
                single[13],
                single[2],
                single[3],
                single[4],
                single[7],
                single[5],
                single[8],
                single[9],
                single[0],
            ]
            rows.append([period, bits, start, *row])
            values.append(row)
        effects = increment(np.array(values), 4)
        results.extend([[period, name, *v] for name, v in zip(SPEC["因素"], effects, strict=True)])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    labels = [
        "区间净额",
        "最后日净额",
        "毛额",
        "手续费",
        "资金费",
        "成交名义",
        "开仓",
        "保护",
        "盘中损失",
        "日初",
    ]
    write_csv(OUTPUT / "profiles.csv", ["区间", "组合", "初始", *labels], rows)
    write_csv(OUTPUT / "effects.csv", ["区间", "因素", *labels], results)
    write_csv(
        OUTPUT / "orders.csv",
        [
            "环境",
            "时点",
            "合约",
            "方向",
            "预算",
            "参考价",
            "目标量",
            "限价",
            "初次结果",
            "初次量",
            "初次额",
            "后续合计量",
            "后续合计额",
            "参与分钟",
        ],
        list(offered(names)),
    )
    arrays = dict(zip(("clock", "ranges", "lot", "market", "tape", "mark"), PRICES[0], strict=True))
    arrays["names"] = names.astype(str)
    for (version, n, e), values in ROUTES.items():
        require(version == 0, "规则版本异常")
        arrays[f"selected-{n}-{e}"] = values[0]
        arrays[f"permit-{n}-{e}"] = values[1]
        arrays[f"pause-{n}"] = LABELS[0, n]
    np.savez_compressed(OUTPUT / "snapshot.npz", **arrays)
    files = {f: digest(OUTPUT / f) for f in ("effects.csv", "profiles.csv", "orders.csv", "snapshot.npz")}
    frozen(proof, {**meta, "files": files, "elapsed": time.monotonic() - t})
    print("四日控制核平", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "启动参数错误")
    main()
