from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import timestamp, utc
from .rate_fit import month_edges
from .rotation_fit import load_months


def shift(stamp, offset):
    date = datetime.fromtimestamp(stamp, timezone.utc)
    index = date.year * 12 + date.month - 1 + offset
    return int(datetime(index // 12, index % 12 + 1, 1, tzinfo=timezone.utc).timestamp())


def scores(values, hours, principal, decay):
    if len(hours) < 3 or len(hours) != len(values) or np.any(hours <= 0):
        raise ValueError("拟合期不足或样本长度不一致")
    profit = values[:, :, 0]
    adverse = profit - 0.5 * values[:, :, 2]
    trend = np.exp2(np.arange(1 - len(hours), 1) / decay)
    excess = adverse.sum(axis=0) - np.maximum(adverse.max(axis=0), 0)
    raw = profit.sum(axis=0) / hours.sum()
    base = adverse.sum(axis=0) / hours.sum()
    recent = (trend[:, None] * adverse).sum(axis=0) / (trend @ hours)
    tail = excess / hours.sum()
    monthly = adverse / hours[:, None]
    noise = monthly.std(axis=0) / np.sqrt(len(hours))
    active = (values[:, :, 1].max(axis=0) < 0.5) & (tail > 0) & (values[:, :, 0].min(axis=0) > -principal)
    robust = np.where(active, 0.4 * base + 0.4 * recent + 0.2 * tail - 0.5 * noise, -np.inf)
    return dict(raw=raw, base=base, recent=recent, robust=robust)


def shrink(rules, performance, keys, ratio):
    lookup = {}
    index = [lookup.setdefault(tuple(r[k] for k in keys), len(lookup)) for r in rules]
    totals = np.bincount(index, weights=performance)
    average = totals / np.bincount(index)
    return performance * (1 - ratio) + average[index] * ratio


def different(rules, score, maximum, include, fields):
    rows = []
    seen = set()
    for i in np.argsort(-score, kind="stable"):
        if not np.isfinite(score[i]):
            continue
        rule = rules[i]
        key = tuple(rule[k] for k in fields)
        if not include(rule) or key in seen:
            continue
        rows.append(rule)
        seen.add(key)
        if len(rows) >= maximum:
            break
    return rows


def portfolio_choices(rules, data, hours, capital, decay):
    criteria = scores(data, hours, capital, decay)
    size = criteria["robust"]
    diversified = 0.5 * size + 0.5 * shrink(
        rules, criteria["base"], ("buying", "selling", "regime", "bias"), 0.7
    )
    family = 0.5 * size + 0.5 * shrink(rules, criteria["base"], ("buying", "selling", "k"), 0.85)
    keys = ("buying", "selling")

    def any_rule(_):
        return True

    def neutral(r):
        return r["regime"] == "neutral"

    def dynamic(r):
        return r["regime"] not in ("long", "short", "neutral")

    return {
        "raw": different(rules, criteria["raw"], 1, any_rule, keys),
        "recent": different(rules, criteria["recent"], 1, any_rule, keys),
        "robust": different(rules, size, 1, any_rule, keys),
        "smoothed": different(rules, diversified, 1, any_rule, keys),
        "basket": different(rules, diversified, 3, any_rule, keys),
        "diverse": different(rules, family, 5, any_rule, keys),
        "dynamic": different(rules, diversified, 3, dynamic, keys),
        "neutral": different(rules, family, 3, neutral, keys),
    }


def joint_fit(rules, data, hours, capital):
    half = np.array_split(np.arange(len(hours)), 4)
    if any(len(group) < 2 for group in half):
        raise ValueError("联合训练要求四个至少两个月的数据段")
    adverse = data[:, :, 0] - data[:, :, 2] * 0.5
    blocks = np.stack([adverse[idx].sum(axis=0) / hours[idx].sum() for idx in half])
    total = adverse.sum(axis=0) / hours.sum()
    stable = (blocks.min(0) > 0) & (data[:, :, 1].max(0) < 0.45) & (data[:, :, 0].min(0) > -capital)
    adjusted = np.where(stable, 0.5 * total + 0.5 * blocks.min(0), -np.inf)
    pooled = shrink(rules, total, ("buying", "selling", "k", "regime", "bias"), 0.65)
    smoothed = 0.5 * adjusted + 0.5 * pooled
    choice = ("buying", "selling")
    return {
        "speed": different(rules, total, 1, lambda _: True, choice),
        "consistent": different(rules, adjusted, 1, lambda _: True, choice),
        "fixed_three": different(rules, adjusted, 3, lambda _: True, choice),
        "regularized": different(rules, smoothed, 1, lambda _: True, choice),
        "neutral_joint": different(rules, smoothed, 1, lambda r: r["regime"] == "neutral", choice),
        "wide_joint": different(rules, smoothed, 3, lambda r: r["stride"] <= 48, choice),
    }


def decisions(folder, start, end, history, window, gap, decay):
    if gap < 1 or window < 3 or history > shift(start, -gap - window):
        raise ValueError("训练期必须覆盖窗口，且至少留出一个完整月")
    rules, data, hours, cfg = load_months(folder, history, shift(end - 1, -gap))
    selected = {}
    indices = {shift(history, n): n for n in range(len(hours) + 1)}
    for left, right in month_edges(start, end):
        cutoff = shift(left, -gap)
        index = indices[cutoff]
        if index < window or index > len(hours):
            raise ValueError("没有足够的已完成月份")
        chosen = portfolio_choices(
            rules, data[index - window : index], hours[index - window : index], cfg["capital"], decay
        )
        selected[utc(left)] = dict(
            start=utc(shift(cutoff, -window)), cutoff=utc(cutoff), end=utc(right), groups=chosen
        )
    return dict(selection=selected, config=cfg, window=window, gap=gap, decay=decay)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--history", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--window", type=int, default=12)
    cli.add_argument("--gap", type=int, default=1)
    cli.add_argument("--decay", type=float, default=6.0)
    args = cli.parse_args()
    plan = decisions(args.folder, args.start, args.end, args.history, args.window, args.gap, args.decay)
    atomic_json(args.output, plan)
    print("months", len(plan["selection"]), "latest", list(plan["selection"])[-1])


if __name__ == "__main__":
    main()
