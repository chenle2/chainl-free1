from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, positive_streaks, rates, replay, scenario_for, timestamp, utc
from .engine import ExecutionCosts
from .signals import changes, common, ema, persist, volatility


def centered(x):
    return x - np.mean(x, axis=1, keepdims=True)


def normalized(x):
    return centered(x) / np.maximum(0.000000001, x.std(axis=1, keepdims=True))


def indicators(panel):
    lp = np.log(panel.close)
    delta = changes(lp, 1)
    vol = volatility(delta, 144)
    median = common(delta)
    beta = ema(delta * median, 336) / np.maximum(ema(median * median, 336), 1e-12)
    residual = np.cumsum(delta - median * np.clip(0.7 * beta + 0.3, 0, 2), axis=0)
    signed = (2 * panel.buy - panel.volume) / np.maximum(panel.volume, 1.0e-12)
    turnover = np.log1p(panel.close * panel.volume)
    funding = panel.funding / panel.open
    groups = {}
    for t in (24, 72, 168, 336):
        alpha = normalized(changes(residual, t))
        rel = normalized(changes(lp, t))
        carry = normalized(ema(-funding, t))
        liquidity = normalized(ema(turnover, t))
        flow = normalized(ema(signed, t))
        risk = normalized(np.log(volatility(delta, t)))
        momentum = changes(lp, t) / (vol * np.sqrt(t))
        groups.update(
            {
                (name, t): v
                for name, v in [
                    ("relative", rel),
                    ("residual", alpha),
                    ("flow", flow),
                    ("risk", risk),
                    ("carry", carry),
                    ("liquidity", liquidity),
                    ("carry_reversion", carry - alpha * 0.5),
                    ("quality", liquidity - risk * 0.75 + carry * 0.5),
                    ("price_flow", rel - flow),
                    ("momentum", momentum),
                    ("relative_trend", momentum * 0.5 + alpha),
                    ("breadth", momentum * 0.45 + common(momentum) * 0.55),
                    ("momentum_carry", momentum + carry * 0.35),
                    ("ema", (lp - ema(lp, t)) / (vol * np.sqrt(t))),
                ]
            }
        )
    return groups


def positions(time, signal, spec):
    step = spec["rebalance"]
    points = np.flatnonzero(((time // 3600 + 2) % step) == 0)
    sampled = signal[points]
    if spec["ranking"]:
        order = np.argsort(np.argsort(sampled, axis=1), axis=1)
        sampled = (order - (signal.shape[1] - 1) / 2) / (signal.shape[1] / 2)
    sides = persist(sampled, spec["threshold"])
    idx = np.searchsorted(points, np.arange(len(time)), side="right")
    return np.vstack((np.zeros_like(sides[:1]), sides))[idx] * spec["direction"]


def adaptive_targets(panel, spec):
    group = indicators(panel)
    if spec["kind"] == "adaptive":
        return positions(panel.time, group[spec["indicator"], spec["lookback"]], spec)
    votes = [positions(panel.time, group[m["indicator"], m["lookback"]], m) for m in spec["members"]]
    return persist(np.mean(votes, axis=0), spec["threshold"])


def assess(side, sample, scenario, fee, offsets):
    ledger = replay(sample, side, scenario, 1, fee)
    pnl = ledger.change
    charged = ledger.fees.sum()
    by_day = pnl.reshape(-1, 24, len(sample.symbols)).sum(axis=1)
    capital = scenario.notional * len(sample.symbols)
    daily = by_day.sum(axis=1) / capital
    running = np.r_[0.0, daily.cumsum()]
    dd = max(np.maximum.accumulate(running) - running)
    monthly = np.add.reduceat(daily, offsets)
    wins = float(np.mean(daily > 1.0e-9))
    breadth = float(np.mean(pnl.sum(axis=0) > 1.0e-9))
    worst = np.sort(daily)[: max(1, len(daily) // 20)].mean()
    _, n = positive_streaks(pnl, 5)
    strong = np.sort(n)[-len(daily) :]
    net = float(daily.sum())
    stressed = net - float(charged / capital) * 0.6
    score = (
        monthly.mean() / (monthly.std() + 0.03)
        + 1.2 * np.mean(monthly > 0)
        + 1.25 * wins
        + 0.55 * breadth
        + 0.04 * strong.mean()
        + 0.2 * np.mean(n >= 12)
        + 0.65 * stressed
        - 1.5 * dd
        + 5 * worst
        + 1.3 * monthly.min()
    )
    return dict(
        score=float(score),
        net=net,
        stress=stressed,
        positive_months=int((monthly > 0).sum()),
        max_drawdown=float(dd),
        positive_days=int((daily > 0).sum()),
        months=monthly.tolist(),
        positive_coins=int((pnl.sum(axis=0) > 0).sum()),
        five=int(n.max()),
        hits=int((n >= 18).sum()),
        fills=int(ledger.fills.sum()),
        winning_hours=int((pnl.sum(axis=1) > 1e-9).sum()),
    )


def grid(panel, groups):
    for (indicator, lookback), signal in groups.items():
        ranking = indicator not in ("momentum", "relative_trend", "breadth", "momentum_carry", "ema")
        for rebalance in (6, 24, 72):
            for threshold in (0.0, 0.5, 0.8) if ranking else (0.2, 0.65, 1.15):
                for direction in (1, -1):
                    spec = dict(
                        kind="adaptive",
                        indicator=indicator,
                        lookback=lookback,
                        ranking=ranking,
                        rebalance=rebalance,
                        threshold=threshold,
                        direction=direction,
                    )
                    yield spec, positions(panel.time, signal, spec)


def search(panel, scenario, start):
    groups = indicators(panel)
    frame = panel.cut(start, int(panel.time[-1]) + 3600)
    idx = panel.time.searchsorted(start)
    fee = rates(frame, scenario)
    months = (frame.time[::24]).astype("datetime64[s]").astype("datetime64[M]").astype(int)
    offsets = np.r_[0, 1 + np.flatnonzero(np.diff(months))]
    candidates = []
    for spec, side in grid(panel, groups):
        result = assess(side[idx:], frame, scenario, fee, offsets)
        candidates.append(dict(spec=spec, **result))
    candidates.sort(key=lambda r: r["score"], reverse=True)
    best = {}
    for c in candidates:
        cfg = c["spec"]
        if c["stress"] > 0 and c["positive_months"] >= len(offsets) * 0.5:
            best.setdefault(cfg["indicator"], cfg)
    pool = []
    for k in (3, 5, 9):
        if k > len(best):
            continue
        members = list(best.values())[:k]
        votes = np.mean(
            [positions(panel.time, groups[m["indicator"], m["lookback"]], m) for m in members], axis=0
        )
        for threshold in (0.0, 0.3, 0.6):
            spec = dict(kind="ensemble", members=members, threshold=threshold)
            score = assess(persist(votes, threshold)[idx:], frame, scenario, fee, offsets)
            pool.append(dict(spec=spec, **score))
    candidates.extend(pool)
    candidates.sort(key=lambda r: r["score"], reverse=True)
    return candidates


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, default="2025-11-15")
    cli.add_argument("--fit-start", type=timestamp, default="2025-12-01")
    cli.add_argument("--fit-end", type=timestamp, default="2026-09-01")
    args = cli.parse_args()
    if not args.start + 336 * 3600 <= args.fit_start < args.fit_end:
        cli.error("预热时段或拟合时段无效")
    args.output.mkdir(exist_ok=True, parents=True)
    panel = load_panel(args.state, "1h", args.start, args.fit_end)
    scenario = scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    candidates = search(panel, scenario, args.fit_start)
    chosen = candidates[0]
    model = dict(
        fit_start=utc(args.fit_start),
        fit_end=utc(args.fit_end),
        spec=dict(chosen["spec"], symbols=list(panel.symbols), seconds=3600),
        scenario=asdict(scenario),
        choices=len(candidates),
        fit=chosen,
    )
    atomic_json(args.output / "model.json", model)
    atomic_json(args.output / "candidates.json", candidates)
    print("selected", chosen, "max5", max(r["five"] for r in candidates))


if __name__ == "__main__":
    main()
