from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from weekday_check import sample_month, month_edges, timestamp, utc, FEES, LABELS, FOLDER, write_csv
from weekday_protection import CHOICES, execute
from sim.net_rate import weights as assigned
from deferral import shift
from conflicting_inputs import choices

ALLOWED = (
    "仅动量与资金费",
    "持仓相对全体",
    "方向冲突停用",
    "分数最多变化一半",
    "仅使用大户持仓比",
    "仅使用全体账户反向",
)


def alternatives(market):
    candidates = {k: v for k, v in choices(market.view) if k in ALLOWED}
    original = candidates["仅动量与资金费"]
    conflict = candidates["方向冲突停用"]
    multiple = candidates["持仓相对全体"]
    if "EVAAUSDT" in market.view.panel.symbols:
        index = market.view.panel.symbols.index("EVAAUSDT")
        note1 = conflict.copy()
        note2 = multiple.copy()
        note1[:, index] = original[:, index]
        note2[:, index] = original[:, index]
    else:
        note1 = conflict
        note2 = multiple
    candidates["冲突停用且固定事件币因子"] = note1
    candidates["直接采用且固定事件币因子"] = note2
    return {k: assigned(v, 1, "both", 2) for k, v in candidates.items()}


def run(offset):
    calendar = month_edges(timestamp("2024-01-01"), timestamp("2026-12-25"))
    selected = {}
    summary = []
    for interval in calendar:
        tag, mo, raw = sample_month(interval)
        a, b = interval
        variants = alternatives(mo)
        np.testing.assert_array_equal(raw, variants["仅动量与资金费"])
        for phase in range(offset, 48, 8):
            first = mo.initial + phase
            day = (mo.view.panel.time[first::48] // 86400 + 3) % 7
            for group, low in (("按期", -1), ("弱日不换仓", CHOICES[tag, phase][1])):
                mask = day == low
                mask[0] = False
                for lag in (1, 2):
                    for method, matrix in variants.items():
                        weights, active = shift(matrix, first, lag, 48, mask, None)
                        for tier in (0, 1) if lag == 1 else (2,):
                            for compound in (False, True):
                                version = (phase, group, method, tier, compound)
                                track = selected.setdefault(
                                    version,
                                    dict(
                                        cash=10000.0,
                                        peak=10000.0,
                                        drawdown=0.0,
                                        worst="",
                                        failed=-1,
                                        orders=0,
                                        fees=0.0,
                                        funding=0.0,
                                        hours=0,
                                        exposure=0.0,
                                        min_equity=10000.0,
                                    ),
                                )
                                prior = track["cash"]
                                if prior > 1.0e-7 and track["failed"] == -1:
                                    values, net, log = execute(
                                        mo,
                                        weights,
                                        first,
                                        lag,
                                        active,
                                        np.inf if compound else 10000.0,
                                        FEES[tier],
                                        prior,
                                    )
                                    if values[6] >= 0:
                                        track["failed"] = a + int(values[6]) * 3600
                                    track["exposure"] += values[5] * len(net)
                                    track["orders"] += int(values[4])
                                    track["fees"] += values[2]
                                    track["funding"] += values[3]
                                    track["min_equity"] = min(track["min_equity"], float(values[7]))
                                else:
                                    net = np.zeros((b - a) // 3600)
                                nav = prior + net.cumsum()
                                peak = np.maximum(track["peak"], np.maximum.accumulate(nav))
                                dd = 1 - nav / peak
                                if dd.max() > track["drawdown"]:
                                    track["drawdown"] = float(dd.max())
                                    track["worst"] = utc(a + 3600 * (1 + int(dd.argmax())))
                                track["peak"] = float(peak[-1])
                                track["cash"] = float(nav[-1])
                                track["hours"] += len(nav)
                                summary.append(
                                    [
                                        phase,
                                        group,
                                        method,
                                        LABELS[tier],
                                        "再投入" if compound else "固定上限",
                                        tag,
                                        prior,
                                        nav[-1],
                                        net.sum(),
                                        track["drawdown"] * 100,
                                    ]
                                )
    rows = []
    for (phase, group, method, tier, compound), t in selected.items():
        n = t["hours"]
        rows.append(
            [
                phase,
                group,
                method,
                LABELS[tier],
                "再投入" if compound else "固定上限",
                n,
                t["cash"],
                (t["cash"] - 10000.0) / n,
                t["drawdown"] * 100,
                t["worst"],
                t["orders"],
                t["fees"],
                t["funding"],
                t["exposure"] / n,
                t["min_equity"],
                utc(t["failed"]) if t["failed"] != -1 else "",
            ]
        )
    print(offset, len(rows), len(summary), flush=True)
    return rows, summary


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        outputs = list(pool.map(run, range(8)))
    rows = sum((v[0] for v in outputs), [])
    summary = sum((v[1] for v in outputs), [])
    columns = ["相位", "依据", "策略", "情景", "本金"]
    write_csv(
        FOLDER / "ratio-continuous.csv",
        [
            *columns,
            "时长",
            "期末净值",
            "每小时净收益",
            "最大回撤",
            "最差时点",
            "成交数",
            "费用",
            "资金费",
            "平均敞口",
            "最差不利估值",
            "净值耗尽 UTC",
        ],
        rows,
    )
    write_csv(
        FOLDER / "ratio-monthly.csv",
        [*columns, "月份", "期初净值", "期末净值", "净变化", "截至月末回撤"],
        summary,
    )
    print(len(rows), len(summary), sum(bool(v[-1]) for v in rows))
