from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .rate_fit import month_edges, sample
from .rate_learning import fit_ridge, training
from .ridge_signal import columns, predict
from .rotation_select import shift


def calibrate(sources, asof, config):
    blocks = []
    start = shift(asof, -config["history"])
    names = None
    for a, b in month_edges(start, asof):
        market, opening = sample(sources[int(utc(a)[:4])], str(config["count"]), a, b)
        order, x = columns(market.panel)
        if names is not None and order != names:
            raise ValueError("不同月份的特征定义不一致")
        names = order
        blocks.append(training(market, x, opening, config["lag"], config["sample_step"], 48, config["embargo"]))
    mean, scale, ridge, _, _ = fit_ridge(blocks, asof - config["embargo"] * 3600, config["penalty"])
    return dict(
        terms=names,
        beta=ridge.coef_[0].tolist(),
        intercept=float(ridge.intercept_[0]),
        mean=mean.tolist(),
        scale=scale.tolist(),
        start=utc(start),
        end=utc(max(b.end for b in blocks)),
        observations=sum(len(b.y) for b in blocks),
    )


def create(template, fitted, size, regime, lead):
    if len(template["spec"]["symbols"]) != size or timestamp(fitted["end"]) >= timestamp(template["asof"]):
        raise ValueError("模型时间或合约数量错误")
    rule = dict(base="ridge", regime=regime, switch=72, filter="squeeze", stride=6)
    return dict(
        template,
        spec=dict(template["spec"], members=[rule], stagger=False),
        regressor=fitted,
        fit_end=fitted["end"],
        lead_sec=lead,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", nargs=2, action="append", required=True)
    parser.add_argument("--learning", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-end", type=timestamp, required=True)
    args = parser.parse_args()
    sources = {int(year): Path(root) for year, root in args.market}
    model = json.loads(args.template.read_text())
    asof = timestamp(model["asof"])
    config = json.loads((args.learning / "learning.json").read_text())
    fit = calibrate(sources, asof, config)
    view, first = sample(sources[int(utc(asof)[:4])], str(config["count"]), asof, args.verify_end)
    if list(view.panel.symbols) != model["spec"]["symbols"]:
        parser.error("评估名单与模板不符")
    with np.load(args.learning / f"{utc(asof)[:7]}-48.npz", allow_pickle=False) as data:
        raw = data["risk_ridge"][first - 3 :]
        reference = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, keepdims=True).clip(1e-9)
        np.testing.assert_allclose(predict(view.panel, fit)[first - 3 :], reference, rtol=1e-8, atol=1e-9)
    for name, regime, lead in [("ridge-short", "all", 330), ("ridge-mix", "mix", 240)]:
        target = args.output / name / "model.json"
        result = create(model, fit, config["count"], regime, lead)
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists() and json.loads(target.read_text()) != result:
            parser.error(f"{name} 已有不同模型")
        atomic_json(target, result)
        print(name, fit["observations"], fit["end"], len(reference) * config["count"], flush=True)


if __name__ == "__main__":
    main()
