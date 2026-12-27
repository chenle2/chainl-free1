from __future__ import annotations

from capital_path import analyze

from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import numpy as np

from iteration_study import LOC, STUDY, matched, utc, timestamp, month_edges
from sim.basket import load_panel
from sim.group_ledger import read
from sim.net_rate import from_frame
from sim.minute_cache import load
from sim.regime_learning import VERSIONS
from sim.regime_report import block_range
from sim.legacy_replay import HourlyPlan
from sim.strategy_replay import HourlyMarket, Targets, settle_hourly, choose
from sim.engine import ExecutionCosts
from sim.rate_audit import write_csv

BEGIN = timestamp("2026-01-01")
END = timestamp("2026-12-25")
TEST = timestamp("2026-05-01")
SOURCE = STUDY / "rolling-recheck" / "walk"
HASHES = read(SOURCE / "hashes.json")


def assemble(dates):
    left, right = dates
    period = utc(left)[:7]
    fitted = read(STUDY / "refit-legacy" / (period + ".json"))["model"]
    assert timestamp(fitted["fit_end"]) <= left - 86400
    out = {}
    for trial in matched(left, right, True):
        k = trial.profile.key
        model = trial.profile.model
        if "members" in model["spec"]:
            model = dict(
                model, spec=dict(model["spec"], members=fitted["spec"]["members"]), fit_end=fitted["fit_end"]
            )
        profile = replace(trial.profile, model=model)
        trial = replace(trial, profile=profile)
        for lag in (1, 2):
            source = trial.propose(lag)
            count = len(source.hours)
            codes = np.zeros((len(VERSIONS), count), dtype=int)
            if left >= TEST:
                path = SOURCE / period / (k + ".npz")
                assert hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[str(path.relative_to(SOURCE))]
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(source.hours, saved["clock"])
                    codes = saved["chosen" if lag == 1 else "delayed"]
                    assert int(saved["through"]) <= left - 86400
            full = np.stack([choose(source.proposals, code) for code in codes])
            other = np.stack([choose(source.secondary, code) for code in codes])
            out[k, lag] = dict(
                base=full,
                other=other,
                gates=source.prepared.limits,
                trigger=source.prepared.trigger,
                params=source.prepared.parameters,
                profile=profile,
            )
    print(period, len(out), flush=True)
    return out


def main(reset):
    first_day = TEST if reset else BEGIN
    tag = "independent" if reset else "continuity"
    periods = month_edges(first_day, END)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        blocks = list(pool.map(assemble, periods))
    panel = load_panel(LOC, "1h", first_day, END)
    view = from_frame(panel, read(LOC / "quotes.json")["rules"])
    market = HourlyMarket(view, None, load(LOC / "execution.npz", panel), 0, len(panel.time))
    start = panel.time.searchsorted(TEST)
    rows = []
    ledger = []
    for k in sorted(set(m[0] for m in blocks[0])):
        for title, lag, expense in (
            ("正常", 1, ExecutionCosts(4.0, 1.0, 5.0)),
            ("增加成本", 1, ExecutionCosts(10.0, 3.0, 5.0)),
            ("输入滞后", 2, ExecutionCosts(4.0, 1.0, 5.0)),
        ):
            data = [r[k, lag] for r in blocks]
            primary = np.concatenate([r["base"] for r in data], axis=1)
            secondary = np.concatenate([r["other"] for r in data], axis=1)
            gates = np.concatenate([r["gates"] for r in data])
            triggers = np.concatenate([r["trigger"] for r in data])
            times = np.arange(len(panel.time))
            example = data[-1]["profile"]
            profile = example.model
            control = None
            names = list(VERSIONS)
            if "continuation" in profile:
                names.append("关闭临时交易")
            for j, version in enumerate(names):
                disabled = j == len(VERSIONS)
                active = triggers.copy()
                if disabled:
                    active[start:] = False
                selected = 0 if disabled else j
                a, b = primary[selected], secondary[selected]
                orders = HourlyPlan(a, b, gates, active, data[-1]["params"])
                proposal = Targets(panel.time, times, times, a[None], orders, b[None], 1, lag, 0)
                score = settle_hourly(market, proposal, example, 0, expense, example.delay)
                original = score.hourly[start:]
                for tag_policy, mode, ratio, active in (
                    ("原策略", 0, 1.0, first_day),
                    ("总仓位上限", 1, 0.98, first_day),
                    ("亏损后按净值缩仓", 2, 0.98, first_day),
                    ("净值上限90%", 1, 0.90, first_day),
                    ("上限从五月生效", 1, 0.98, TEST),
                    ("从五月按净值缩仓", 2, 0.98, TEST),
                ):
                    if reset and active == TEST and tag_policy in ("上限从五月生效", "从五月按净值缩仓"):
                        continue
                    curve, fee, paid, orders, gross, units, measure = analyze(
                        market, proposal, expense, example.delay, mode, ratio, active
                    )
                    if mode == 0:
                        np.testing.assert_array_equal(curve, score.hourly)
                    path = curve[start:]
                    before = 10000.0 + float(curve[:start].sum())
                    if before <= 1.0e-8:
                        raise ValueError("观察期开始时资金已耗尽")
                    nav = before + np.r_[0.0, path.cumsum()]
                    stop = np.flatnonzero(nav[1:] <= 1.0e-7)
                    end_time = utc(panel.time[start + stop[0]]) if len(stop) else ""
                    drawdown = np.max(1.0 - nav / np.maximum.accumulate(nav))
                    risk = measure[start:]
                    diff = path - original
                    months = []
                    span = []
                    for first, last in month_edges(TEST, END):
                        idx = (panel.time[start:] >= first) & (panel.time[start:] < last)
                        gain = diff[idx].sum()
                        span.append(idx.sum())
                        months.append(gain)
                        ledger.append(
                            [
                                k,
                                title,
                                version,
                                tag_policy,
                                utc(first)[:7],
                                idx.sum(),
                                original[idx].sum(),
                                path[idx].sum(),
                                gain,
                            ]
                        )
                    low, high = block_range(np.array(months), np.array(span), 5000, 7881)
                    rows.append(
                        [
                            k,
                            title,
                            version,
                            tag_policy,
                            len(path),
                            before,
                            nav[-1],
                            path.mean(),
                            original.mean(),
                            diff.mean(),
                            drawdown * 100,
                            fee[start:].sum(),
                            paid[start:].sum(),
                            orders[start:].sum(),
                            gross[start:].mean(),
                            int(risk[:, 0].sum()),
                            risk[:, 1].max(),
                            risk[:, 2].max(),
                            int((risk[:, 2] > 1.0 + 1.0e-7).sum()),
                            risk[:, 4].sum(),
                            end_time,
                            low,
                            high,
                            int((np.array(months) > 1.0e-7).sum()),
                        ]
                    )
    write_csv(
        STUDY / ("classification/capital-" + tag + ".csv"),
        [
            "账户",
            "场景",
            "迭代",
            "规模约束",
            "小时数",
            "期初净值",
            "期末净值",
            "每小时净收益",
            "对照每小时",
            "增量",
            "回撤%",
            "费用",
            "资金费",
            "成交笔数",
            "平均名义持仓",
            "强制收缩小时数",
            "最大事前敞口比",
            "按开盘净值最大敞口比",
            "按开盘净值超额小时数",
            "缩减金额",
            "耗尽 UTC",
            "配对下界",
            "配对上界",
            "改善月份",
        ],
        rows,
    )
    write_csv(
        STUDY / ("classification/capital-monthly-" + tag + ".csv"),
        ["账户", "场景", "迭代", "规模约束", "月", "时长", "对照", "新规则", "增量"],
        ledger,
    )
    print(tag, len(rows), sum(bool(r[20]) for r in rows), flush=True)


if __name__ == "__main__":
    main(False)
    main(True)
