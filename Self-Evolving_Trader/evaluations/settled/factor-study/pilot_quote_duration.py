from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_public_evaluate import SPEC as TERMS
from forward_public_inputs import VENUES, candles, now, request
from forward_top_context import NAMES, PREVIOUS, T, verify
from forward_top_context import ROOT as FRESH
from forward_top_context import SPEC as ANCHOR
from fresh_trial import DEST, source_view
from pilot_confirm_ticket import STEPS, ideal, number
from pilot_recent_history import sources
from pressure_audit import HOME, tab
from pressure_forward_rotation import risk_at
from pressure_recent_replay import allocation
from pressure_recent_sources import BEGIN

from microstructure.funding import read_rates
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.observed_top import allocate, first_snapshot
from sim.public_marks import settle
from sim.quote_recheck import book_window
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "duration-quotes-166"
PLAN = OUTPUT.with_suffix(".json")
KEY = "736607b157eec05c3f011a28ff894f9fc8d3dd983644b2c6d753ee30957cc99d"
SPEC = read(PLAN)["design"]
FIRST = SPEC["开始"]
HOURS = SPEC["次数"] * SPEC["周期"]
LAST = FIRST + (HOURS + SPEC["相位"] - 1) * 3600
CLOSE = LAST + 900 + 60


def histories():
    cert = verify()
    folder = FRESH / "cache"
    anchor = ANCHOR["锚点"]
    market, _ = sources(folder, anchor)
    units = allocation(market, 52, 0, (anchor - BEGIN) // 3600 + 1)[0]
    earlier = HOME / "recent-replay-96"
    history = tab(earlier / "decisions.csv")
    recorded = history[(history.偏移 == 0) & (history.策略 == 52)]
    np.testing.assert_allclose(units[: len(recorded)], recorded[list(NAMES)].values, rtol=0, atol=1e-8)
    goals = {BEGIN + i * 3600: w for i, w in enumerate(units)}
    for point in [*TERMS["时点"], T]:
        reference = cert if point == T else read(PREVIOUS / str(point) / "history.json")
        for i, row in enumerate(reversed(reference["data"]["targets"])):
            key = point - i * 3600
            np.testing.assert_allclose(goals.setdefault(key, np.asarray(row)), row, rtol=0, atol=1e-8)
    view, _ = source_view(folder, read(DEST / "trial.json"), T)
    p = view.panel
    with np.load(earlier / "replay.npz", allow_pickle=False) as z:
        lot = z["lot"]
    terms = cert["terms"]
    labels = ["step", "minimum", "notional"]
    np.testing.assert_allclose(
        lot, np.asarray([[float(terms[v][k]) for v in NAMES] for k in labels]), rtol=0, atol=1e-10
    )
    result = {}
    for t in range(FIRST, FIRST + HOURS * 3600, 3600):
        ix = np.searchsorted(p.time, t - 3600)
        require(p.time[ix - 1] + 7200 == t and t in goals, "信号时刻没有覆盖")
        blocked = risk_at(t, p.close[:ix])["8"]["flag"]
        result[t] = {
            n: float(w)
            for n, w, guard in zip(NAMES, goals[t], blocked, strict=True)
            if not (guard and w < 0) and abs(w) * 23.52 >= float(terms[n]["notional"])
        }
    return terms, result


def timeline(client, name):
    base = OUTPUT / "market"
    file = base / (name + ".npz")
    if not file.exists():
        blocks = [(a, min(a + 720 * 60, CLOSE)) for a in range(FIRST, CLOSE, 720 * 60)]
        prices = []
        for mark in (False, True):
            samples = []
            for a, b in blocks:
                samples.append(candles(client, name, a, b, mark))
                time.sleep(0.15)
            prices.append(np.concatenate(samples))
        events = request(
            client,
            VENUES["perp"] + "/fundingRate",
            {"symbol": name, "startTime": FIRST * 1000, "endTime": CLOSE * 1000 - 1, "limit": 500},
        )
        rates = read_rates(events, {name}, FIRST * 1000, CLOSE * 1000)
        np.savez_compressed(
            file, trade=prices[0], mark=prices[1], rates=np.asarray([v[1:] for v in rates]).reshape(-1, 3)
        )
    with np.load(file, allow_pickle=False) as data:
        require(len(data["trade"]) == len(data["mark"]) == (CLOSE - FIRST) // 60, "分钟缺口")
        return data["trade"], data["mark"], data["rates"].tolist()


def gather(state, proxy):
    base = OUTPUT / "market"
    base.mkdir(parents=True, exist_ok=True)
    index = OUTPUT / "market.json"
    if not index.exists():
        terms, signals = histories()
        symbols = sorted(set().union(*[set(v) for v in signals.values()]))
        require(CLOSE * 1000 <= now(), "回放未结束")
        observations = {}
        for t in range(FIRST, LAST + 1, 3600):
            due = (t + 900) * 1000
            observations[str(t)] = book_window(state / "quotes.sqlite3", symbols, due, due + 90000)
        print(
            "信号与最优报价",
            len(symbols),
            len(signals),
            sum(len(v) for v in observations.values()),
            flush=True,
        )
        frozen(
            index,
            {
                "signals": {str(k): v for k, v in signals.items()},
                "rules": terms,
                "books": observations,
                "symbols": symbols,
                "received": now(),
            },
        )
    config = read(index)
    with (
        httpx.Client(timeout=10, trust_env=False, proxy=proxy) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        market = dict(
            zip(
                config["symbols"],
                pool.map(lambda name: timeline(client, name), config["symbols"]),
                strict=True,
            )
        )
    return config, market


def cohort(t, config, market):
    opening = t + 900
    slot = (t - FIRST) // 60 + 13
    eligible = []
    skipped = {}
    for name, weight in config["signals"][str(t)].items():
        ticks, marks, _ = market[name]
        order, reason = ideal(
            name, number(weight), number(ticks[slot, 3]), number(marks[slot, 3]), config["rules"][name]
        )
        if order:
            eligible.append(order)
        else:
            skipped[name] = reason
    chosen = sorted(eligible, key=lambda v: (-round(abs(float(v["weight"])), 10), v["symbol"]))[:2]
    names = [v["symbol"] for v in chosen]
    first, books = first_snapshot(config["books"][str(t)], names, opening * 1000, 2500, 90000)
    if first is None:
        return {"valid": False, "error": "开仓截面缺失", "decision": t, "selected": names}
    orders = {"at": opening, "published": (t + 840) * 1000, "selected": chosen, "decisions": {"原版": names}}
    wallet = allocate(orders, books, TERMS, STEPS)["原版"]
    active = [v["symbol"] for v in wallet["trades"]]
    exits = {}
    start = (opening - FIRST) // 60
    context = {name: (market[name][0][start:], market[name][1][start:], market[name][2]) for name in active}
    for length in SPEC["窗口"]:
        due = opening + length * 60
        finish, quotes = first_snapshot(
            config["books"][str(t + length * 60)], active, due * 1000, 2500, 90000
        )
        if finish is None:
            exits[str(length)] = {"valid": False, "error": "结算截面缺失"}
            continue
        try:
            cleared = settle(wallet, opening, context, quotes, TERMS)
        except ValueError as error:
            if "深度不足" not in str(error):
                raise
            exits[str(length)] = {"valid": False, "error": str(error)}
            continue
        exits[str(length)] = {k: v for k, v in cleared.items() if k != "path"}
        exits[str(length)]["time"] = finish
    return {
        "decision": t,
        "start": opening,
        "quote": first,
        "selected": names,
        "excluded": skipped,
        "positions": wallet,
        "closing": exits,
        "valid": all(q["valid"] for q in exits.values()),
        "diagnostic": True,
        "pricingRule": t + 840,
    }


def score(data):
    periods = []
    for phase in range(SPEC["相位"]):
        group = data[phase :: SPEC["相位"]]
        require(len(group) == SPEC["次数"], "相位样本缺失")
        common = [r for r in group if r["valid"]]
        require(common, "没有完整配对")
        series = np.array([[r["closing"][str(n)]["net"] for n in SPEC["窗口"]] for r in common])
        change = series[:, 2] - series[:, 0]
        hours = (group[-1]["decision"] - group[0]["decision"]) / 3600 + 6
        if group[-1]["valid"]:
            hours += (group[-1]["closing"]["360"]["time"] / 1000 - group[-1]["start"] - 360 * 60) / 3600
        active = sum(len(r["positions"]["trades"]) for r in common)
        totals = series.sum(axis=0)
        rates = totals / hours if len(group) == len(common) else [None] * 3
        periods.append(
            [
                phase,
                group[0]["decision"],
                len(group),
                len(common),
                active,
                hours,
                *totals,
                *rates,
                change.sum(),
                change.sum() - max(0, change.max()),
                int((change > 1e-8).sum()),
                int((change < -1e-8).sum()),
            ]
        )
    return periods


def main(state, proxy):
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    cert = OUTPUT / "proof.json"
    source = {"plan": KEY, "script": digest(Path(__file__))}
    if cert.exists():
        proof = read(cert)
        require(all(proof[k] == v for k, v in source.items()), "程序变化")
        require(all(digest(OUTPUT / k) == v for k, v in proof["files"].items()), "结果变化")
        print("已核验", OUTPUT)
        return
    table, market = gather(state, proxy)
    data = [cohort(t, table, market) for t in range(FIRST, FIRST + HOURS * 3600, 3600)]
    frozen(OUTPUT / "cohorts.json", data)
    summary = score(data)
    fields = (
        "相位 首次 判断 完整 开仓 小时 一小时 三小时 六小时 一时均 三时均 六时均 延长增量 去最佳 改善 退化"
    )
    write_csv(OUTPUT / "phases.csv", fields.split(), summary)
    files = {
        str(file.relative_to(OUTPUT)): digest(file)
        for file in [
            OUTPUT / "market.json",
            OUTPUT / "cohorts.json",
            OUTPUT / "phases.csv",
            *sorted((OUTPUT / "market").glob("*.npz")),
        ]
    }
    frozen(cert, {**source, "files": files, "diagnostic": True, "received": now()})
    print("持有时长核对", len(data), sum(r["valid"] for r in data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path)
    cli.add_argument("--proxy")
    args = cli.parse_args()
    main(args.state, args.proxy)
