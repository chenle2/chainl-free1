from __future__ import annotations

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
                path = score.hourly[start:]
                assert score.failure >= start
                before_nav = 10000.0 + score.hourly[:start].sum()
                stopped = utc(panel.time[score.failure]) if score.failure < len(times) else ""
                if control is None:
                    control = score
                np.testing.assert_array_equal(score.hourly[:start], control.hourly[:start])
                before = control.hourly[start:]
                diff = path - before
                nav = before_nav + np.r_[0.0, path.cumsum()]
                decline = (1.0 - nav / np.maximum.accumulate(nav)).max() * 100
                days = diff.reshape(-1, 24).sum(1)
                months = []
                duration = []
                for first, last in month_edges(TEST, END):
                    use = (panel.time[start:] >= first) & (panel.time[start:] < last)
                    months.append(diff[use].sum())
                    duration.append(use.sum())
                    ledger.append([k, title, version, utc(first)[:7], use.sum(), path[use].sum(), months[-1]])
                lo, hi = block_range(np.array(months), np.array(duration), 5000, 302483)
                rows.append(
                    [
                        k,
                        title,
                        version,
                        len(path),
                        path.sum(),
                        path.mean(),
                        before.mean(),
                        diff.mean(),
                        decline,
                        (control.fee - score.fee) / len(path),
                        (control.funding - score.funding) / len(path),
                        int(np.sum(np.array(months) > 1.0e-7)),
                        lo,
                        hi,
                        (diff.sum() - np.sort(days)[-3:].sum()) / len(path),
                        before_nav,
                        stopped,
                    ]
                )
    write_csv(
        STUDY / ("classification/price-events-" + tag + ".csv"),
        ["账户", "条件", "版本", "月份", "小时数", "累计净收益", "相对增量"],
        ledger,
    )
    write_csv(
        STUDY / ("classification/price-" + tag + ".csv"),
        [
            "账户",
            "条件",
            "版本",
            "小时数",
            "累计净收益",
            "每小时净收益",
            "对照每小时",
            "增量",
            "回撤%",
            "费用节省",
            "资金费节省",
            "改善月份",
            "配对下界",
            "配对上界",
            "排除三个最好日期后每小时增量",
            "核对期初净值",
            "耗尽 UTC",
        ],
        rows,
    )
    print(len(rows), len(ledger))


if __name__ == "__main__":
    main(False)
    main(True)
