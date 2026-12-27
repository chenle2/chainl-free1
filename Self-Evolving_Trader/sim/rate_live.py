from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import load_panel, timestamp
from .net_rate import factors, from_frame, targets


def build(frozen, cohort, blend, stagger):
    count = int(frozen["universe"])
    names = cohort["symbols"][:count]
    selected = [r["rule"] for r in frozen["leaders"][:blend]]
    if (
        len(selected) != blend
        or len(set(names)) != count
        or timestamp(cohort["source_end"]) >= timestamp(cohort["asof"])
    ):
        raise ValueError("缺少经过校验的候选或完整名单")
    return dict(
        spec=dict(kind="rate", seconds=3600, symbols=names, members=selected, stagger=stagger),
        fit_end=frozen["cutoff"],
        asof=cohort["asof"],
        ranking_end=cohort["source_end"],
        capital=frozen["capital"],
        lag_hours=frozen["lag"],
        threshold=frozen["turn_floor"],
        scenario=dict(notional=frozen["capital"], costs=frozen["costs"]),
        lead_sec=840,
    )


def allocate(view, model, anchor, boundary):
    return decide(view, model, anchor, boundary, None)


def decide(view, model, anchor, boundary, reference):
    from .portfolio_policy import market_allocation

    frame = view.panel
    spec = model["spec"]
    lag = model["lag_hours"]
    if tuple(spec["symbols"]) != frame.symbols or frame.time[-1] + 3600 * (lag + 1) != boundary:
        raise ValueError("模型市场或决策时间不一致")
    first = (anchor - int(frame.time[0])) // 3600
    inputs = None
    if "regressor" in model:
        from .ridge_signal import fitted_inputs, protected

        rule = spec["members"][0]
        inputs = fitted_inputs(frame, model["regressor"])
        value = protected(inputs, first, lag, rule)
        stride = rule["stride"]
    else:
        value, stride = targets(factors(frame), first, lag, spec["members"], spec["stagger"])
    value, stride, event, weak, restricted, direction = market_allocation(
        view, value, stride, first, lag, model, reference, inputs
    )
    w = value[-1]
    if not np.isfinite(w).all() or abs(w).sum() > 1 + 1e-9 or abs(w).max() > 0.25 + 1e-9:
        raise ValueError("组合权重无效")
    return dict(
        rate=True,
        reinvest=bool(model.get("reinvest")),
        recovery=bool(event[-1]),
        weak=bool(weak[-1]),
        restricted=[s for s, cut in zip(frame.symbols, restricted[-1]) if cut],
        weights=dict(zip(frame.symbols, w.tolist())),
        volume=dict(zip(frame.symbols, view.volume[-1].tolist())),
        threshold=model["threshold"],
        due=(boundary - anchor) % (stride * 3600) == 0,
        restore=False,
        stride=stride,
        **direction,
    )


def forecast(root, model, anchor, boundary):
    from .paper import refresh_hour

    names = model["spec"]["symbols"]
    cutoff = boundary - model["lag_hours"] * 3600
    if timestamp(model["fit_end"]) > cutoff or timestamp(model["ranking_end"]) > cutoff:
        raise ValueError("使用了决策时点后的模型或排名")
    refresh_hour(root, cutoff, names)
    start = timestamp(model["asof"]) - 40 * 86400
    meta = json.loads((root / "quotes.json").read_text())
    frame = load_panel(root, "1h", start, cutoff, universe=names)
    view = from_frame(frame, meta["rules"])
    reference = None
    if "market_cycle" in model:
        policy = model["market_cycle"]
        offset = policy["days"] * 86400
        prior = load_panel(
            root,
            start=start - offset,
            end=cutoff - offset,
            interval="1h",
            universe=[policy["symbol"]],
            required_funding=False,
        )
        if not np.array_equal(prior.time + offset, frame.time):
            raise ValueError("市场基准与策略时钟不一致")
        reference = prior.close[:, 0]
    return decide(view, model, anchor, boundary, reference)


def set_budget(state, signal, quotes):
    plan = signal.get("allocation")
    if not plan or not plan.get("rate"):
        return
    principal = state["capital"]
    plan["requested"] = dict(plan["weights"])
    plan["scheduled"] = plan["due"]
    nav = state["mark"]["nav"]
    if any(value is None for value in nav.values()):
        state["invalid"] = True
        plan["due"] = False
        return
    equity = principal + sum(nav.values())
    reference = max(principal, equity) if plan.get("reinvest") else principal
    budget = 0.98 * max(0.0, min(reference, equity))
    current = {s: pos["qty"] * quotes[s][0] for s, pos in state["positions"].items() if pos["qty"]}
    gross = sum(abs(v) for v in current.values())
    if not plan["due"] and gross > equity and gross > 0.0:
        plan["due"] = True
        plan["restore"] = True
        plan["weights"] = {s: current.get(s, 0) / gross for s in state["positions"]}
    if not plan["due"]:
        return
    plan["equity"] = equity
    plan["position_base"] = reference
    targets_now = {}
    unchanged = []
    for s, value in plan["weights"].items():
        cap = min(budget * 0.25, 0.0025 * plan["volume"][s])
        target = min(cap, max(-cap, value * budget))
        old = current.get(s, 0.0)
        if old * target > 0 and abs(target - old) < plan["threshold"] * budget:
            target = old
            unchanged.append(s)
        targets_now[s] = target
    scale = min(1.0, budget / max(1.0e-9, sum(abs(x) for x in targets_now.values())))
    plan["preserve_units"] = unchanged if scale >= 1.0 - 1.0e-12 else []
    plan["weights"] = {s: scale * v / reference for s, v in targets_now.items()}
    plan["restore"] = True


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pool", type=Path, required=True)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--asof", required=True)
    cli.add_argument("--blend", type=int, default=1)
    cli.add_argument("--stagger", action="store_true")
    cli.add_argument("--reinvest", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("已有模型，保留原有存档")
    config = json.loads(args.frozen.read_text())
    snapshots = json.loads((args.pool / "pool.json").read_text())["cohorts"]
    cohort = next(x for x in snapshots if timestamp(x["asof"]) == timestamp(args.asof))
    out = build(config, cohort, args.blend, args.stagger)
    if args.reinvest:
        out["reinvest"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.frozen.with_name("evaluation.json")
    if report_path.exists() and not args.reinvest:
        report = json.loads(report_path.read_text())
        key = {1: "leader", 3: "three", 5: "five"}.get(args.blend, "")
        if args.stagger:
            key += "-stagger"
        for source, dest in (("standard", "test"), ("stress", "stress"), ("later", "later")):
            if key not in report["results"]:
                break
            data = report["results"][key][source]
            normalized = dict(
                data,
                daily_positive=data["positive_days"],
                net_pct=data["return_pct"],
                drawdown_pct=data["max_dd_pct"],
                first_utc=report["start"],
                end_utc=report["end"],
            )
            atomic_json(args.output.parent / (dest + ".json"), normalized)
    atomic_json(args.output, out)
    print(out["spec"]["members"], out["asof"], flush=True)


if __name__ == "__main__":
    main()
