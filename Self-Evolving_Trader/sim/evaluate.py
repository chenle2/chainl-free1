from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from microstructure import tradeflow
from microstructure.replay import hourly_bars
from . import cards, config as C, data, llm
from .ai_decider import AIDecider
from .card_features import features, similarity
from .engine import BarDecision, EpisodeRunner, ExecutionCosts, ZonePlan


def midnight(day):
    return int(datetime.combine(date.fromisoformat(day), datetime.min.time(), timezone.utc).timestamp())


def split_windows(frame, train_end, test_start, test_end):
    times = frame.time.to_numpy()
    if len(times) <= C.WARMUP_BARS or not np.all(np.diff(times) == C.BASE_TF_SEC):
        raise ValueError("评估需要连续的 15 分钟行情")
    if "available_ms" in frame and (frame.available_ms > (frame.time + C.BASE_TF_SEC) * 1000).any():
        raise ValueError("存在收盘后延迟到达的数据，请使用按实际可用时间对齐的行情")
    if not times[0] < train_end < test_start < test_end <= times[-1] + C.BASE_TF_SEC:
        raise ValueError("请按时间顺序指定数据覆盖范围内的训练、验证和测试边界")
    if train_end > C.TRAIN_END:
        raise ValueError("训练边界超过 local_dates.json 配置的截止日期")
    windows = {}
    for name, left, right in (("train", times[0], train_end), ("validation", train_end, test_start),
                              ("test", test_start, test_end)):
        start = max(C.WARMUP_BARS, int(times.searchsorted(left)))
        stop = int(times.searchsorted(right))
        windows[name] = range(start, stop - C.MAX_BARS + 1, C.MAX_BARS)
        if not windows[name]:
            raise ValueError(f"{name} 缺少完整评估窗口")
    return windows


def replay(frame, start, policy, costs):
    runner = EpisodeRunner(policy, f"window_{int(frame.time.iloc[start])}", costs=costs, use_ticks=False)
    runner.begin(frame, start - 1)
    for j in range(start, start + C.MAX_BARS):
        if runner.feed(frame, j):
            break
    runner.finish_data_end()
    return runner.ep


class Breakout:
    def __init__(self, market):
        self.market = market
        self.signal = None

    def plan(self, warmup):
        recent = warmup.tail(20)
        cycle = "上涨通道" if recent.close.iloc[-1] >= recent.ema20.iloc[-1] else "下跌通道"
        return ZonePlan(cycle, float(recent.high.max()), float(recent.low.min()))

    def decide(self, ctx, state):
        if self.signal is not None or state.position or state.pending:
            return BarDecision("hold")
        bar = ctx.iloc[-1]
        atr = float(bar.atr)
        if atr <= 0:
            return BarDecision("hold")
        sign = 1 if bar.close >= bar.ema20 else -1
        cycle = "上涨通道" if sign == 1 else "下跌通道"
        entry = float(bar.high if sign == 1 else bar.low) + sign * .1 * atr
        flow = tradeflow.features(ctx, self.market["interval"])
        context = dict(self.market, flow=flow)
        x = [sign, sign * (bar.close - bar.ema20) / atr, sign * (bar.close - bar.open) / atr,
             atr / bar.close, sign * (flow.get("imbalance") or 0.)]
        self.signal = (cycle, int(bar.time), context, np.asarray(x, dtype=float))
        return BarDecision("place_stop", "buy" if sign == 1 else "sell", entry, entry - sign * 2.5 * atr,
                           entry + sign * 3 * atr, entry + sign * 5 * atr, cycle=cycle, market_context=context)


@dataclass(frozen=True)
class Ridge:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    def predict(self, x):
        return float((x - self.center) / self.scale @ self.weights + self.bias)

    @classmethod
    def fit(cls, samples):
        if len(samples) < 8:
            raise ValueError("训练时段有效信号不足 8 个")
        x, y = (np.array(values) for values in zip(*samples))
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-10] = 1
        z = (x - center) / scale
        weights = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - y.mean()))
        return cls(center, scale, weights, float(y.mean()))


def build_libraries(training, use_ai):
    raw, reduced = defaultdict(list), defaultdict(list)
    methods = Counter()
    for card in training:
        score = cards.action_credit(card)
        if not score:
            continue
        cycle = card["cycle"]
        raw[cycle].append(card)
        side = reduced[cycle]
        side.append(card)
        same = [c for c in side if (cards.action_credit(c) > 0) == (score > 0)]
        if len(same) < C.COMPRESS_TRIGGER:
            continue
        kept, _, method = cards.compress_side(same, "正向" if score > 0 else "负向", use_ai=use_ai)
        methods[method] += 1
        ids = {c["card_id"] for c in kept}
        reduced[cycle] = [c for c in side if c["card_id"] in ids or (cards.action_credit(c) > 0) != (score > 0)]
    return {"none": {}, "raw": raw, "compressed": reduced}, dict(methods)


def retrieve(library, cycle, stamp, context):
    return cards.select_cards(library.get(cycle, []), stamp, context, C.CARDS_PER_SIDE)


def local_scores(signal, model, libraries):
    cycle, stamp, context, x = signal
    estimate = model.predict(x)
    query = features(context)
    scores, counts = {}, {}
    for name, library in libraries.items():
        pool = retrieve(library, cycle, stamp, context)
        pool.sort(key=lambda c: similarity(query, features(c["market_context"])), reverse=True)
        near = pool[:8]
        counts[name] = len(near)
        errors = [cards.action_credit(c) - model.predict(c["x"]) for c in near]
        scores[name] = estimate + sum(errors) / (len(errors) + 8)
    return scores, counts


def local_row(frame, start, market, costs, model, libraries):
    policy = Breakout(market)
    ep = replay(frame, start, policy, costs)
    if policy.signal is None:
        return {"scores": {}, "hits": {}, "net_R": 0., "gross_R": 0., "filled": False}
    scores, hits = local_scores(policy.signal, model, libraries)
    return dict(scores=scores, hits=hits, net_R=ep.net_R or 0., gross_R=ep.gross_R or 0., filled=ep.net_R is not None)


def choose_threshold(rows):
    values = [r["scores"]["none"] for r in rows if r["scores"]]
    if not values:
        raise ValueError("验证时段没有入场信号")
    candidates = [float(np.quantile(values, q)) for q in (0, .25, .5, .75)]
    return max(candidates, key=lambda t: sum(r["net_R"] for r in rows
                                             if r["scores"] and r["scores"]["none"] >= t))


def evaluation_context(frame):
    hourly = hourly_bars(frame)
    hourly["ema20"] = data._ema(hourly.close, 20)
    hourly["atr"] = data._atr(hourly, C.ATR_PERIOD)

    def closed(cutoff, n):
        visible = hourly[hourly.time + 3600 <= cutoff]
        return visible.tail(n).reset_index(drop=True) if n else visible

    return replace(C.SimulationContext.offline(), h1_provider=closed)


def ai_policy(market, library, stamp, context):
    hits = []

    def provider(cycle, around_time, market_context=None):
        chosen = retrieve(library, cycle, around_time, {**(market_context or {}), **market})
        hits.append(len(chosen))
        return cards.render_cards(chosen, context)

    return AIDecider(provider, stamp, temperature=0., context=context), hits


def summarize(rows, names):
    output = {}
    count = min(sum(r[name]["filled"] for r in rows) for name in names)
    for name in names:
        results = [r[name] for r in rows]
        net = np.asarray([r["net_R"] for r in results])
        diff = net - np.asarray([r["none"]["net_R"] for r in rows])
        curve = np.r_[0., net.cumsum()]
        filled = [r for r in results if r["filled"]]
        output[name] = dict(first_n_fills=count, first_n_net_R=sum(r["net_R"] for r in filled[:count]),
                            gross_R=sum(r["gross_R"] for r in results), windows=len(net), fills=sum(r["filled"] for r in results),
                            with_cards=sum(r["cards"] > 0 for r in results), net_R=float(net.sum()),
                            mean_R=float(net.mean()), paired_delta_R=float(diff.mean()),
                            max_drawdown_R=float((np.maximum.accumulate(curve) - curve).max()))
    return output


def evaluate(frame, windows, market, costs, policy_name):
    use_ai = policy_name == "ai"
    context = evaluation_context(frame)
    samples, training = [], []
    for i in windows["train"]:
        policy = ai_policy(market, {}, int(frame.time.iloc[i - 1]), context)[0] if use_ai else Breakout(market)
        ep = replay(frame, i, policy, costs)
        if not use_ai and policy.signal is not None:
            samples.append((policy.signal[3], (ep.net_R or 0.) if ep else 0.))
        if ep is None:
            continue
        for card in cards.extract_cards_from_episode(asdict(ep), frame, context=context):
            card.update(market)
            if not use_ai:
                card["x"] = policy.signal[3]
            training.append(card)
    libraries, methods = build_libraries(training, use_ai)
    report = dict(policy=policy_name, market=market, training_windows=len(windows["train"]),
                  cards={name: sum(map(len, lib.values())) for name, lib in libraries.items()},
                  compression=methods, max_training_end=max((c["meta"]["end_time"] for c in training), default=None))
    if use_ai:
        report["model"] = llm.model_config()["model"]
    else:
        model = Ridge.fit(samples)
        report["ridge"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(model).items()}
    for split in ("validation", "test"):
        rows = []
        if not use_ai:
            observations = [local_row(frame, i, market, costs, model, libraries) for i in windows[split]]
            if split == "validation":
                report["threshold"] = choose_threshold(observations)
        for k, i in enumerate(windows[split]):
            row = {"start": int(frame.time.iloc[i])}
            for name, library in libraries.items():
                if use_ai:
                    ai, hits = ai_policy(market, library, int(frame.time.iloc[i - 1]), context)
                    ep = replay(frame, i, ai, costs)
                    row[name] = dict(cards=sum(hits), gross_R=(ep.gross_R or 0.) if ep else 0., net_R=(ep.net_R or 0.) if ep else 0.,
                                     filled=ep is not None and ep.net_R is not None)
                else:
                    obs = observations[k]
                    score = obs["scores"].get(name)
                    accept = score is not None and score >= report["threshold"]
                    row[name] = dict(cards=obs["hits"].get(name, 0), score=score,
                                     gross_R=obs["gross_R"] if accept else 0.,
                                     net_R=obs["net_R"] if accept else 0., filled=accept and obs["filled"])
            rows.append(row)
        report[split] = summarize(rows, libraries)
        report[split + "_rows"] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description="按 UTC 划分不重叠窗口。ai 模式会调用已配置的外部模型。")
    parser.add_argument("--database", type=Path, help="只读行情库路径，配合 --source 和 --symbol 使用")
    parser.add_argument("--symbol")
    parser.add_argument("--source", choices=["binance_spot", "binance"])
    parser.add_argument("--policy", choices=["ridge", "ai"], default="ridge")
    for option in ("train-end", "test-start", "test-end"):
        parser.add_argument("--" + option, type=midnight, required=True, metavar="YYYY-MM-DD")
    for field in ("spread", "slippage", "commission"):
        parser.add_argument("--" + field, type=float, required=True, metavar="BPS")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出文件已存在")
    if any((args.database, args.source, args.symbol)):
        if not args.database or not args.database.is_file() or not args.source or not args.symbol:
            parser.error("必须同时指定现有行情库、数据源和品种")
        os.environ.update(TRADER_SNAPSHOT_DB=str(args.database.resolve()), TRADER_REPLAY_SOURCE=args.source,
                          TRADER_REPLAY_SYMBOL=args.symbol.upper())
    source, symbol = data.replay_market() or ("mt5", "XAUUSD")
    costs = ExecutionCosts(args.spread, args.slippage, args.commission)
    market = dict(source=source, symbol=symbol, interval="15m", cost_bps=asdict(costs))
    frame = data.load_m15()
    windows = split_windows(frame, args.train_end, args.test_start, args.test_end)
    report = evaluate(frame, windows, market, costs, args.policy)
    report["dates_utc"] = {k: datetime.fromtimestamp(value, timezone.utc).date().isoformat()
                           for k, value in (("train_start", int(frame.time.iloc[0])), ("validation_start", args.train_end),
                                            ("test_start", args.test_start), ("test_end_exclusive", args.test_end))}
    report.update(interval_utc="left_closed_right_open", start=int(frame.time.iloc[0]),
                  last=int(frame.time.iloc[-1]), train_end=args.train_end, test_start=args.test_start, test_end=args.test_end,
                  window_bars=C.MAX_BARS, bars=len(frame))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
