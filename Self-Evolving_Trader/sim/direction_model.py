from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .directional import hold
from .exposure_guard import exceeds_net_short
from .signals import changes, ema, volatility


def indicators(panel):
    lp = np.log(panel.close)
    btc = panel.symbols.index("BTCUSDT")
    returns = np.clip(changes(lp, 1), -0.12, 0.12)
    market = np.median(returns, axis=1)
    vol = np.maximum(1e-5, volatility(market, 168).ravel())
    each = volatility(returns, 168)
    funding = panel.funding / panel.open
    flow = 2 * panel.buy / np.maximum(panel.volume, 1e-8) - 1
    money = np.log1p(panel.volume * panel.close)
    shock = (abs(returns) > 2.5 * each).mean(axis=1)
    columns = dict(
        market_volatility=np.log(vol),
        median_volatility=np.log(np.median(each, axis=1)),
        btc_risk=each[:, btc] / vol,
        daily_extremes=ema(shock, 24),
        weekly_extremes=ema(shock, 168),
    )
    for n in (6, 24, 72, 168, 672):
        move = changes(lp, n)
        relative = move / (np.sqrt(n) * each)
        trend = np.median(relative, axis=1)
        carry = np.arcsinh(ema(funding, n) * 1e4)
        dispersion = np.percentile(move, 80, axis=1) - np.percentile(move, 20, axis=1)
        common = ema(np.mean(returns / each, axis=1) ** 2, n)
        average = ema(np.mean((returns / each) ** 2, axis=1), n)
        block = dict(
            trend=trend,
            btc=move[:, btc] / (np.sqrt(n) * each[:, btc]),
            breadth=np.sign(move).mean(axis=1),
            flow=np.median(ema(flow, n), axis=1),
            median_carry=np.median(carry, axis=1),
            mean_carry=np.mean(carry, axis=1),
            funding_dispersion=np.std(carry, axis=1),
            common=common / np.maximum(average, 1e-9),
            volatility_change=np.log(np.maximum(volatility(market, n).ravel(), 1e-6) / vol),
            dispersion=np.log1p(dispersion),
            relative_btc=(np.median(move, axis=1) - move[:, btc]) / (np.sqrt(n) * vol),
            volume=np.median(ema(money, n) - ema(money, 336), axis=1),
            signed_square=np.sign(trend) * trend**2,
        )
        columns.update({f"{k}_{n}": v for k, v in block.items()})
    matrix = np.stack([v.ravel() for v in columns.values()], axis=1)
    if not np.isfinite(matrix).all():
        raise ValueError("市场方向特征缺失")
    return list(columns), matrix


def labels(view, first, config, matrix):
    from .rate_learning import TrainingBlock

    frame = view.panel
    horizon = config["horizon"]
    start = np.arange(first, len(frame.time) - horizon - config["embargo"], config["stride"])
    if not len(start) or first <= config["lag"]:
        raise ValueError("没有完整的市场方向训练窗口")
    end = start + horizon
    carry = frame.funding.cumsum(axis=0)
    gain = (frame.open[end] - frame.open[start] - carry[end] + carry[start]) / frame.open[start]
    market = np.where(view.live[start], np.clip(gain, -0.95, 0.95), 0.0).mean(axis=1)
    rows = start - 1 - config["lag"]
    return TrainingBlock(int(frame.time[end[-1]]) + 3600, matrix[rows], np.sign(market)[:, None])


def train(markets, start, end, config):
    from .rate_fit import sample, month_edges
    from .rate_learning import fit_ridge

    if min(config["history"], config["horizon"], config["stride"], config["lag"], config["embargo"]) < 1:
        raise ValueError("训练和预测间隔必须为正")
    queue = deque(maxlen=config["history"])
    archive = {}
    for left, right in month_edges(start, end):
        key = utc(left)[:7]
        view, first = sample(markets[int(key[:4])], "20", left, right)
        names, x = indicators(view.panel)
        if len(queue) == queue.maxlen:
            origin = int(view.panel.time[first - 1 - config["lag"]])
            mean, scale, model, _, _ = fit_ridge(queue, origin, config["penalty"])
            archive[key] = dict(
                symbols=list(view.panel.symbols),
                terms=names,
                mean=mean.tolist(),
                scale=scale.tolist(),
                beta=model.coef_.ravel().tolist(),
                bias=float(np.ravel(model.intercept_)[0]),
                observations=sum(len(sample.x) for sample in queue),
                end=utc(max(sample.end for sample in queue)),
            )
        queue.append(labels(view, first, config, x))
    if not archive:
        raise ValueError("市场方向模型缺少完整的预热数据")
    return dict(config=config, months=archive)


def scored(panel, model, anchor, lag):
    if "direction" not in model:
        return model
    spec = model["direction"]
    key = utc(anchor)[:7]
    fit = spec["months"][key]
    if timestamp(fit["end"]) > timestamp(key + "-01") - (1 + lag) * 3600:
        raise ValueError("方向标签晚于可用数据时点")
    terms, data = indicators(panel)
    if terms != fit["terms"] or list(panel.symbols) != list(fit["symbols"]):
        raise ValueError("市场方向特征或币种顺序不一致")
    scale = np.asarray(fit["scale"])
    if np.any(scale <= 0) or len(scale) != len(terms):
        raise ValueError("方向模型的尺度无效")
    standardized = np.clip((data - np.asarray(fit["mean"])) / scale, -5, 5)
    values = standardized @ np.asarray(fit["beta"]) + fit["bias"]
    if not np.isfinite(values).all():
        raise ValueError("市场方向评分无效")
    return dict(model, direction_score=values)


def rotate(weights, params, first, lag):
    spec = params["direction"]
    cadence = spec["config"]["stride"]
    score = hold(params["direction_score"], first, lag, cadence)
    active = score > spec["threshold"]
    switch = active & exceeds_net_short(weights, spec["net_short"])
    return np.where(switch[:, None], 1.0 / weights.shape[1], weights), switch, score


def main():
    from .model_set import save

    cli = argparse.ArgumentParser()
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", default=["blend-momentum", "blend-volatility"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threshold", type=float, default=0.35)
    cli.add_argument("--net-short", type=float, default=0.25)
    cli.add_argument("--direction-first", action="store_true")
    args = cli.parse_args()
    if not 0 <= args.net_short <= 1 or not 0 < args.threshold <= 1:
        cli.error("方向切换或净空头阈值无效")
    src = {int(y): Path(p) for y, p in args.market}
    config = dict(history=12, horizon=6, embargo=24, lag=1, stride=6, penalty=0.5)
    archive = train(src, args.start, args.end, config)
    params = dict(archive, threshold=args.threshold, net_short=args.net_short)
    if args.direction_first:
        params["before_selloff"] = True
    models = {}
    for group in args.groups:
        if Path(group).name != group or group in ("", ".", ".."):
            cli.error("策略名称无效")
        model = json.loads((args.base / group / "model.json").read_text())
        month = model["asof"][:7]
        if model["lag_hours"] != config["lag"] or model["spec"]["kind"] != "rate":
            cli.error("方向规则需要同一决策滞后的组合模型")
        if model["spec"]["symbols"] != list(archive["months"][month]["symbols"]):
            cli.error("方向模型交易池与模板不一致")
        if args.direction_first and "selloff" not in model:
            cli.error("仅在同时启用跌幅减仓和方向切换时选择优先级")
        prefix = "direction-first-" if args.direction_first else "direction-"
        models[prefix + group] = dict(model, direction=params)
    digests = save(args.output, models)
    path = args.output / "versions.json"
    versions = json.loads(path.read_text()) if path.exists() else {}
    atomic_json(path, {**versions, **digests})
    print(len(archive["months"]), list(digests))


if __name__ == "__main__":
    main()
