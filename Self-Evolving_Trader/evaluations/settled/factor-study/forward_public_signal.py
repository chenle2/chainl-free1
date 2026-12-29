from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_public_inputs import (
    HOME,
    HOUR,
    KEY,
    NAMES,
    ROOT,
    SPEC,
    align,
    candles,
    check,
    now,
)
from fresh_trial import ANCHOR, DEST, REFERENCE, coverage, prior, source_view
from pilot_recent_history import BASE, sources
from pressure_forward_rotation import risk_at
from pressure_recent_replay import allocation
from pressure_recent_sources import BEGIN, STOP, TRIGGERS, decide, directions

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.monthly_entry import Model, factors
from sim.regime_observation import digest
from sim.time_coverage import factors as sizing

TRAINED = HOME / "monthly-feedback-142"


def verified(t):
    file = ROOT / str(t) / "sources.json"
    record = read(file)
    require(record["plan"] == KEY and record["t"] == t and record["issued"] < t * 1000, "整点前输入未封存")
    require(record["script"] == digest(Path(__file__).with_name("forward_public_inputs.py")), "采集版本变化")
    require(tuple(record["files"]) == NAMES, "币种顺序变化")
    require(
        all(digest(file.parent / "inputs" / (s + ".json")) == h for s, h in record["files"].items()),
        "行情记录不一致",
    )
    return record


def blocks(t, close):
    anchor = SPEC["前次"]
    times = np.arange(anchor - HOUR, t - HOUR, HOUR)
    delayed = np.full((len(times), len(NAMES), 6), np.nan)
    cash = np.full((len(times), len(NAMES), 2), np.nan)
    counts = []
    for j, name in enumerate(NAMES):
        value = read(ROOT / str(t) / "inputs" / (name + ".json"))
        require(value["symbol"] == name and value["received"] < t * 1000, "持仓接收时间异常")
        require(value["start"] == times[0] and value["stop"] == times[-1] + HOUR, "持仓时间缺失")
        aligned = align(value["observations"], value["start"], value["stop"]).reshape(-1, 12, 6)
        valid = np.isfinite(aligned) & (aligned > 0)
        count = valid.sum(1)
        average = np.log(np.where(valid, aligned, 1.0)).sum(1) / np.maximum(count, 1)
        average[count < 8] = np.nan
        delayed[:, j] = average
        days = value["days"]
        end = (t // 86400 - 1) * 86400
        require(
            len(set(days)) == len(days) and all(end - 28 * 86400 <= d < end for d in days), "日线内容超前"
        )
        counts.append(len(days))
        for candle in value["candles"]:
            h = (int(candle[0]) // 1000 - int(times[0])) // HOUR
            require(candle[0] == times[h] * 1000 and np.isnan(cash[h, j, 0]), "重复现货成交时段")
            price = float(candle[4]) * (1 if value["spot"] == name else 1000)
            if float(candle[7]) > 0 and abs(np.log(price / close[h, j])) <= 0.5:
                cash[h, j] = float(candle[7]), float(candle[10])
    require(np.isfinite(delayed[:, :, [0, 2, 3, 4]]).all(), "活跃持仓量不足")
    return delayed, cash, counts


def signal(state, t):
    anchor = SPEC["前次"]
    history, _ = sources(state, anchor)
    base = history[0].panel
    events = [STOP + HOUR, *range(BASE, anchor + 1, HOUR)]
    old, _ = coverage(base, anchor, (ANCHOR - int(base.time[0])) // HOUR - 44, TRIGGERS + events)
    view, btc = source_view(state, read(DEST / "trial.json"), t)
    p = view.panel
    n = (t - anchor) // HOUR
    require(tuple(p.symbols) == NAMES and len(p.time) == len(base.time) + n, "小时数据不连续")
    np.testing.assert_array_equal(p.close[:-n], base.close)
    latest, amount, days = blocks(t, p.close[-n:])
    cash = np.concatenate([history[4], amount])
    observed = np.concatenate([history[2], latest])
    pairs = np.concatenate([old, latest[:, :, 3] - latest[:, :, 4]])
    clock = np.arange(BEGIN - 5 * HOUR, t + HOUR, HOUR)
    weights = directions(pairs, view, btc, prior(DEST, REFERENCE), clock)
    np.testing.assert_allclose(weights[:-n], history[1], atol=1e-8, rtol=0)
    choices = decide(view, weights, observed, cash, len(clock))
    result, _, _ = allocation((view, weights, observed, None, cash, None, choices), 52, 0, len(clock) - 5)
    reference = read(ROOT.parent / "pilot-controlled" / str(anchor) / "intent.json")["data"]
    np.testing.assert_allclose(result[-n - 1], reference["scores"], atol=1e-8, rtol=0)
    warning = risk_at(t, p.close[-25:])["8"]["flag"]
    coverage24 = (np.isfinite(cash[-24:, :, 0]) & (cash[-24:, :, 0] > 0)).sum(0)
    return {
        "targets": result[-26:].tolist(),
        "observed": observed[-50:, :, [0, 2, 3, 4]].tolist(),
        "warnings": warning,
        "spot": coverage24.tolist(),
        "days": days,
        "cutoff": int(p.time[-1] + HOUR),
    }


def combine_tape(client, start, end):
    def slot(name):
        parts = [candles(client, name, a, min(a + 720 * 60, end), False) for a in range(start, end, 720 * 60)]
        return np.concatenate(parts)[:, 3:8]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return np.stack(list(pool.map(slot, NAMES)), axis=1)


def before(state, t, proxy):
    check(t)
    verified(t)
    area = ROOT / str(t)
    threshold = t * 1000
    file = area / "history.json"
    quotes = area / "history.npz"
    if not file.exists():
        require(now() < threshold, "整点前信号准备期已结束")
        data = signal(state, t)
        if not quotes.exists():
            with httpx.Client(timeout=8, proxy=proxy, trust_env=False) as client:
                bars = combine_tape(client, t - 25 * HOUR, t - HOUR)
            np.savez_compressed(quotes, bars=bars)
        issued = now()
        require(issued < threshold and data["cutoff"] == t - HOUR, "历史输入已迟到")
        frozen(
            file,
            {
                "plan": KEY,
                "script": digest(Path(__file__)),
                "receipt": digest(area / "sources.json"),
                "issued": issued,
                "archive": digest(quotes),
                "paper": True,
                "data": data,
            },
        )
    entry = read(file)
    require(
        entry["archive"] == digest(quotes)
        and entry["plan"] == KEY
        and entry["script"] == digest(Path(__file__)),
        "历史档案不一致",
    )
    require(
        entry["receipt"] == digest(area / "sources.json") and entry["issued"] < threshold, "行情收据时间异常"
    )
    print(
        "预热核验", entry["issued"], len(entry["data"]["targets"]), len(entry["data"]["warnings"]), flush=True
    )
    return entry


def model(names, t):
    f = TRAINED / "training.csv"
    require(digest(f) == read(TRAINED / "proof.json")["training"], "模型版本异常")
    with f.open(encoding="utf-8-sig") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["年份"] == "2026"
            and r["名单"] == "0"
            and r["月份"] == "12"
            and int(r["窗口"]) == SPEC["优先窗口"]
            and r["模型"] == "原"
        ]
    require([v["变量"] for v in rows] == names, "模型字段变化")
    first = rows[0]
    require(all(int(r["最后结算"]) + HOUR <= int(r["起点"]) < t for r in rows), "模型标签未到期")
    return Model(
        int(first["样本"]),
        int(first["最后结算"]),
        float(first["截距"]),
        *(np.array([float(r[k]) for r in rows]) for k in ("均值", "尺度", "系数")),
        read(TRAINED.with_suffix(".json"))["design"]["限制"],
    )


def predict(t, data, history, minutes):
    level = np.array(data["targets"], dtype=float)
    tape = np.full((26 * 60, len(NAMES), 5), np.nan)
    tape[: 24 * 60] = history
    tape[24 * 60 : 25 * 60 + SPEC["计划分钟"]] = minutes
    observed = np.zeros((50, len(NAMES), 6))
    observed[:, :, [0, 2, 3, 4]] = np.asarray(data["observed"])
    frame, names, _ = factors(level, tape.reshape(26, 60, len(NAMES), 5), observed, SPEC["计划分钟"])
    fit = model(names, t)
    scores = fit.estimate(frame[-1])
    days = np.asarray(data["days"])[None, :]
    spot = np.asarray(data["spot"])[None, :]
    flags = [np.ones(len(NAMES))]
    for mode in (1, 8, 2):
        flags.append(sizing(level[-1:], scores[None, :], days, spot, np.array([t]), 1, mode, 0, 8, 20, 20)[0])
    return {
        "scores": scores.tolist(),
        "predictions": dict(zip(SPEC["对照"], [v.tolist() for v in flags], strict=True)),
        "cutoff": fit.latest,
        "training": fit.count,
        "fields": names,
        "values": [[float(v) if np.isfinite(v) else None for v in row] for row in frame[-1]],
    }


def freeze(t, proxy):
    check(t)
    verified(t)
    area = ROOT / str(t)
    source = area / "history.json"
    proof = read(source)
    output = area / "intent.json"
    start = t + SPEC["计划分钟"] * 60
    stop = t + SPEC["执行分钟"] * 60
    require(
        proof["issued"] < t * 1000
        and proof["archive"] == digest(area / "history.npz")
        and proof["script"] == digest(Path(__file__)),
        "历史输入变化",
    )
    if not output.exists():
        require(start * 1000 <= now() < stop * 1000, "不在决策期")
        with httpx.Client(timeout=6, proxy=proxy, trust_env=False) as client:
            minutes = combine_tape(client, t - HOUR, start)
        prices = area / "minutes.npz"
        np.savez_compressed(prices, bars=minutes)
        with np.load(area / "history.npz", allow_pickle=False) as raw:
            pred = predict(t, proof["data"], raw["bars"], minutes)
        issued = now()
        require(issued < stop * 1000, "开仓窗口开始前未完成判断")
        frozen(
            output,
            {
                "plan": KEY,
                "history": digest(source),
                "minutes": digest(prices),
                "t": t,
                "issued": issued,
                "action": stop,
                "paper": True,
                "model": digest(TRAINED / "training.csv"),
                "program": digest(Path(__file__)),
                "selection": pred,
            },
        )
    intent = read(output)
    require(
        intent["program"] == digest(Path(__file__))
        and intent["history"] == digest(source)
        and intent["minutes"] == digest(area / "minutes.npz"),
        "已冻结的决策变化",
    )
    require(start * 1000 <= intent["issued"] < stop * 1000, "决策时点异常")
    print("目标已冻结", intent["issued"], intent["selection"]["training"], flush=True)
    return intent


if __name__ == "__main__":
    action, t, proxy = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if action == "prepare":
        before(Path(sys.argv[4]), t, proxy)
    elif action == "freeze":
        freeze(t, proxy)
    else:
        raise ValueError(action)
