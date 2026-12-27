from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from math import lcm
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .cycle_study import history
from .direction_model import scored
from .engine import ExecutionCosts
from .mark_risk import minute_path, upper_at_adverse_price
from .net_rate import RateMarket, factors, rate_summary, signals
from .portfolio_policy import apply_policy, bear_portfolio, finalize
from .predicted import forecasts
from .rate_audit import write_csv
from .rate_fit import inventory, month_edges, sample
from .ridge_signal import RiskInputs, prepare, protected


def phases(model):
    if "regressor" not in model:
        period = model["spec"]["members"][0]["stride"]
        return lcm(period, model["neutral"]["stride"]) if "neutral" in model else period
    rule = model["spec"]["members"][0]
    periods = [72, 6]
    if rule["regime"] != "all":
        periods.append(48)
    if "market_cycle" in model:
        periods.append(model["market_cycle"]["check"])
    if "neutral" in model:
        periods.append(model["neutral"]["stride"])
    return lcm(*periods)


def load_models(folder, groups):
    raw = {}
    docs = {}
    for name in groups:
        if name in raw or Path(name).name != name or name in (".", ".."):
            raise ValueError("重复或无效的模拟账户")
        content = (folder / name / "model.json").read_bytes()
        raw[name] = hashlib.sha256(content).hexdigest()
        model = json.loads(content)
        if model["spec"]["kind"] != "rate" or len(model["spec"]["members"]) != 1 or model["spec"]["stagger"]:
            raise ValueError("仅核对逐时运行的单规则组合账户")
        docs[name] = model
    return raw, docs


def execution(views, first, phase, offset, model, constant, inputs, reference, hedge, neutral):
    rule = model["spec"]["members"][0]
    if "regressor" in model:
        raw = protected(inputs, first + phase, offset, rule)
    else:
        raw = constant
    if not any(
        k in model
        for k in ("market_recovery", "market_cycle", "short_guard", "neutral", "selloff", "direction")
    ):
        return raw, rule["stride"]
    if "regressor" not in model:
        from .directional import hold

        raw = hold(raw, first + phase, offset, rule["stride"])
    base = apply_policy(
        views.panel, raw, rule["stride"], first + phase, offset, model, reference, hedge, neutral
    )
    return finalize(views, base, first + phase, offset, model, inputs, neutral)[:2]


@dataclass(frozen=True)
class TradingMonth:
    start: int
    end: int
    view: RateMarket
    initial: int
    models: dict
    fixed: dict
    inputs: RiskInputs | None
    previous: dict
    alternative: dict
    neutral: dict
    stress: dict

    def plan(self, name, phase, lag):
        if phase < 0 or self.start + phase * 3600 >= self.end:
            raise ValueError("策略启动时间超出评估月份")
        return execution(
            self.view,
            self.initial,
            phase,
            lag,
            self.models[name],
            self.fixed.get(name),
            self.inputs,
            self.previous.get(name),
            self.alternative.get(name),
            self.neutral.get(name),
        )

    def stop_index(self, start, before, path, book):
        failed = np.flatnonzero(before + np.cumsum(path) <= 1.0e-7)
        failure = int(failed[0]) if failed.size else len(path)
        if not self.stress:
            return failure
        log = np.zeros((len(path), book.shape[1]))
        log[:start, :2] = before
        log[start:] = book
        for date, values in self.stress.items():
            if date >= self.start + failure * 3600 or date + 86400 <= self.start + start * 3600:
                continue
            upper = upper_at_adverse_price(log, self.view.panel.time[self.initial :], date, values)
            hits = np.flatnonzero(upper <= 0.0)
            if hits.size:
                failure = min(failure, (date - self.start) // 3600 + int(hits[0] // 60))
        return failure

    def settle(self, name, phase, lag, costs, before, plan):
        model = self.models[name]
        first = self.initial + phase
        weights, stride = plan
        result, book = inventory(
            self.view,
            weights,
            first,
            stride,
            before,
            np.inf if model.get("reinvest") else model["capital"],
            costs,
            lag,
            model["threshold"],
            0.0025,
            0.25,
        )
        if result[6] > 1.0001:
            raise ValueError(f"{name} {utc(self.start)} 仓位超过可用净值")
        p = self.view.panel
        adverse = book[:, 0] + np.sum(
            book[:, 2:] * np.where(book[:, 2:] < 0, p.high[first:], p.low[first:]), axis=1
        )
        path = np.r_[np.zeros(phase), result[0]]
        failure = self.stop_index(phase, before, path, book)
        if failure < len(path):
            path[failure:] = 0
            path[failure] = -before - float(path[:failure].sum())
        return path, result, float(adverse.min()), failure


def periods(sources, predictions, models, start, end, intraday):
    btc, calendar = history(sources, start, end)
    for left, right in month_edges(start, end):
        period = utc(left)[:7]
        year = int(period[:4])
        view, initial = sample(sources[year], "20", left, right)
        p = view.panel
        needs_ml = any("regressor" in m for m in models.values())
        inputs = prepare(p, forecasts(predictions[year], period, p, initial)) if needs_ml else None
        constants = factors(p)
        previous = {}
        fixed = {}
        alternative = {}
        neutral = {}
        for name, model in models.items():
            if "regressor" not in model:
                fixed[name] = signals(constants, model["spec"]["members"][0])
            if "neutral" in model:
                neutral[name] = signals(constants, model["neutral"])
            if "market_cycle" in model:
                policy = model["market_cycle"]
                alternative[name] = bear_portfolio(constants, policy)
                grid = p.time - model["market_cycle"]["days"] * 86400
                index = calendar.searchsorted(grid)
                if not np.array_equal(calendar[index], grid):
                    raise ValueError("历史对照价格错位")
                previous[name] = btc[index]
        stress = {
            date: minute_path(path, p, date, date + 86400)
            for date, path in intraday.items()
            if left <= date < right
        }
        active = {k: scored(p, m, left, m["lag_hours"] + 1) for k, m in models.items()}
        yield TradingMonth(
            left, right, view, initial, active, fixed, inputs, previous, alternative, neutral, stress
        )


def run(sources, predictions, models, start, end, intraday, all_phases):
    sets = {}
    for name, m in models.items():
        standard = ExecutionCosts(**m["scenario"]["costs"])
        count = phases(m) if all_phases else 1
        terms = [(str(i), i, m["lag_hours"], standard) for i in range(count)]
        terms.extend(
            [
                ("stress", 0, m["lag_hours"], ExecutionCosts(10.0, 3.0, 5.0)),
                ("later", 0, m["lag_hours"] + 1, standard),
            ]
        )
        for label, phase, delay, fees in terms:
            sets[name, label] = dict(
                phase=phase,
                lag=delay,
                cost=fees,
                balance=m["capital"],
                pnl=[],
                charge=0.0,
                funding=0.0,
                gross=0.0,
                peak=0.0,
                orders=0,
                stopped=None,
                low=m["capital"],
                monthly={},
            )
    for sample_month in periods(sources, predictions, models, start, end, intraday):
        left, right = sample_month.start, sample_month.end
        period = utc(left)[:7]
        for (name, label), ledger in sets.items():
            if ledger["stopped"] is not None:
                ledger["pnl"].extend([0.0] * ((right - left) // 3600))
                ledger["monthly"][period] = 0.0
                continue
            phase = ledger["phase"]
            before = ledger["balance"]
            plan = sample_month.plan(name, phase, ledger["lag"])
            path, res, floor, failure = sample_month.settle(
                name, phase, ledger["lag"], ledger["cost"], before, plan
            )
            _, _, cost, fund, count, _, peak, gross = res
            ledger["peak"] = max(ledger["peak"], peak)
            ledger["low"] = min(ledger["low"], floor)
            if failure < len(path):
                ledger["stopped"] = utc(left + failure * 3600)
                ledger["charge"] = ledger["funding"] = ledger["gross"] = None
                ledger["orders"] = None
            else:
                ledger["charge"] += cost
                ledger["funding"] += fund
                ledger["gross"] += gross
                ledger["orders"] += count
            ledger["pnl"].extend(path.tolist())
            ledger["monthly"][period] = float(path.sum())
            ledger["balance"] = max(0.0, before + float(path.sum()))
        print(period, len(sets), flush=True)
    result = {}
    for (name, label), state in sets.items():
        capital = models[name]["capital"]
        totals = rate_summary(state["pnl"], capital)
        if (
            not np.isclose(capital + totals["net"], state["balance"], atol=1.0e-6)
            or totals["hours"] != (end - start) // 3600
        ):
            raise ValueError("净值或自然小时总数与记账记录不一致")
        row = dict(totals, peak=state["peak"], min_bound=state["low"], stopped=state["stopped"])
        if label in ("0", "later", "stress"):
            row.update(
                first_utc=utc(start),
                end_utc=utc(end),
                fees=state["charge"],
                funding=state["funding"],
                trades=state["orders"],
                monthly=state["monthly"],
                average_nominal=state["gross"] / totals["hours"] if state["gross"] is not None else None,
            )
        result.setdefault(name, {})[label] = row
    return result


def write(folder, results, hashes):
    folder.mkdir(exist_ok=True, parents=True)
    out = []
    for name, samples in results.items():
        phases = [v for label, v in samples.items() if label.isdecimal()]
        speed = np.asarray([v["usdt_per_hour"] for v in phases])
        standard = samples["0"]
        summary = dict(
            count=len(speed),
            positive=int(np.sum(speed > 0)),
            median=float(np.median(speed)),
            worst=float(speed.min()),
            best=float(speed.max()),
            drawdown=float(max(v["max_dd_pct"] for v in phases)),
            failures=sum(bool(v["stopped"]) for v in phases),
        )
        meta = dict(model=hashes[name], summary=summary, metrics=samples)
        atomic_json(folder / (name + ".json"), meta)
        out.append(
            [
                name,
                standard["hours"],
                standard["net"],
                standard["usdt_per_hour"],
                samples["stress"]["usdt_per_hour"],
                samples["later"]["usdt_per_hour"],
                standard["max_dd_pct"],
                summary["count"],
                summary["positive"],
                summary["median"],
                summary["worst"],
                summary["best"],
                summary["drawdown"],
                summary["failures"],
            ]
        )
    write_csv(
        folder / "comparison.csv",
        [
            "账户",
            "自然小时",
            "整点净收益",
            "整点每小时",
            "提高成本后每小时",
            "信号延迟一小时后每小时",
            "整点回撤 %",
            "启动时间数",
            "盈利启动时间数",
            "每小时中位数",
            "最低每小时",
            "最高每小时",
            "最大回撤最差 %",
            "净值耗尽起点数",
        ],
        out,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--predictions", nargs=2, action="append", required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--marks", type=Path, required=True)
    cli.add_argument("--all-phases", action="store_true")
    args = cli.parse_args()
    sources = {int(y): Path(f) for y, f in args.market}
    archive = {int(y): Path(f) for y, f in args.predictions}
    days = {timestamp(k[:10]): args.marks for k in json.loads((args.marks / "manifest.json").read_text())}
    hashes, models = load_models(args.models, args.groups)
    outcome = run(sources, archive, models, args.start, args.end, days, args.all_phases)
    write(args.output, outcome, hashes)


if __name__ == "__main__":
    main()
