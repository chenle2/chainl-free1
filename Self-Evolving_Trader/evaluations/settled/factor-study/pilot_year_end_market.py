from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_family_context import ROOT as OBSERVATIONS
from forward_margin_history import BEGIN_HOUR, COLUMNS, recent
from forward_margin_history import ROOT as SNAPSHOTS
from forward_public_inputs import NAMES, VENUES, now, request
from pilot_fresh_market import mark_price
from pilot_hour_extension import OUTPUT as PRIOR
from pressure_audit import HOME
from pressure_forward_market import frame

from microstructure.funding import read_rates
from microstructure.history import closed_rows
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.market_append import append_funding, append_market
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "year-end-extension-244"
PLAN = OUTPUT.with_suffix(".json")
KEY = "e2a584ff5a20d8130c5c35186bb90e949a0f16f75c2235edde90282651584352"
SPEC = read(PLAN)["design"]
START = SPEC["重叠"]
STOP = SPEC["终点"]
PERIOD = SPEC["分块分钟"] * 60


def quotation(client, folder, kind, name, a, b):
    path = folder / f"{kind}-{a}-{b}.json"
    terms = {"symbol": name, "startTime": a * 1000, "endTime": b * 1000 - 1}
    if kind == "fundingRate":
        terms["limit"] = 500
    else:
        terms.update(interval="1m", limit=(b - a) // 60)
    if not path.exists():
        require(b * 1000 <= now(), "请求了未来数据")
        rows = request(client, VENUES["perp"] + "/" + kind, terms)
        frozen(path, {"params": terms, "kind": kind, "received": now(), "rows": rows, "plan": KEY})
        time.sleep(0.20)
    data = read(path)
    require(
        data["params"] == terms
        and data["received"] >= b * 1000
        and data["plan"] == KEY
        and data["kind"] == kind,
        "记录不符",
    )
    return data["rows"]


def retrieve(client, name, kind, url, args):
    folder = OUTPUT / "raw" / name
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{kind}-{args['startTime']}.json"
    if not path.exists():
        require(args["endTime"] < now(), "未关闭的小时")
        rows = request(client, url, args)
        frozen(path, {"params": args, "rows": rows, "endpoint": url, "known": now(), "plan": KEY})
        time.sleep(0.23)
    response = read(path)
    require(
        response["plan"] == KEY
        and response["params"] == args
        and response["endpoint"] == url
        and response["known"] > args["endTime"],
        "原始归档不一致",
    )
    return response["rows"]


def hourly(client, name):
    old = read(SNAPSHOTS / str(SPEC["前锚点"]) / "raw" / (name + ".json"))
    start = SPEC["追加"]
    require(
        old["symbol"] == name and int(old["candles"][-1][0]) + 3600000 == start * 1000, "先前时钟对接错误"
    )
    args = {"symbol": name, "startTime": start * 1000, "endTime": STOP * 1000 - 1}
    copy = dict(old)
    for tag, url, params in [
        ("candles", VENUES["perp"] + "/klines", dict(args, interval="1h")),
        ("rates", VENUES["perp"] + "/fundingRate", args),
        (
            "cash",
            "https://data-api.binance.vision/api/v3/klines",
            dict(args, interval="1h", symbol=old["spot"]),
        ),
    ]:
        if tag == "cash" and not old["cash"]:
            continue
        copy[tag] = old[tag] + retrieve(client, name, tag, url, params)
    collection = {}
    for metric in COLUMNS:
        shift = 300000 if metric == "takerlongshortRatio" else 0
        raw = {
            int(r["timestamp"]): r
            for r in old["interest"][metric]
            if int(r["timestamp"]) + shift < start * 1000
        }
        for a in range(start, STOP, 32 * 3600):
            b = min(STOP, a + 32 * 3600)
            params = {
                "symbol": name,
                "startTime": a * 1000 - shift,
                "endTime": b * 1000 - 1 - shift,
                "limit": 500,
                "period": "5m",
            }
            rows = retrieve(client, name, metric, "https://fapi.binance.com/futures/data/" + metric, params)
            for r in rows:
                t = int(r["timestamp"])
                if a * 1000 <= t + shift < b * 1000:
                    require(t not in raw, "持仓资料重复")
                    raw[t] = r
        collection[metric] = [v for _, v in sorted(raw.items())]
    copy["interest"] = collection
    copy["received"] = now()
    candles = list(closed_rows(copy["candles"], 3600, BEGIN_HOUR, STOP))
    require([r[0] for r in candles] == list(range(BEGIN_HOUR, STOP, 3600)), "小时连续性未通过")
    return copy


def retrieve_episode(client, name):
    return (*instrument(client, name), hourly(client, name))


def instrument(client, name):
    folder = OUTPUT / "quotes" / name
    folder.mkdir(exist_ok=True, parents=True)
    tapes = []
    marks = []
    for a in range(START, STOP, PERIOD):
        b = min(STOP, a + PERIOD)
        tapes.append(frame(quotation(client, folder, "klines", name, a, b), a, b))
        marks.append(mark_price(quotation(client, folder, "markPriceKlines", name, a, b), a, b))
    funding = quotation(client, folder, "fundingRate", name, START, STOP)
    rates = read_rates(funding, {name}, START * 1000, STOP * 1000)
    require(
        len(rates) == len(funding)
        and len({r[1] for r in rates}) == len(rates)
        and all(r[3] > 0 or not r[2] for r in rates),
        "资金费记录有误",
    )
    print("公开市场", name, len(tapes), len(rates), flush=True)
    return np.concatenate(tapes), np.concatenate(marks), rates


def merge(tape, marks, rates, records):
    with np.load(PRIOR / "minutes.npz", allow_pickle=False) as past:
        dates, full, mark, overlap_prices, overlap_mark = append_market(
            past, np.arange(START, STOP, 60), tape, marks, NAMES, START, SPEC["追加"], STOP, SPEC["单位"]
        )
    hours = dates[::60]
    with np.load(OBSERVATIONS / str(SPEC["前锚点"]) / "observations.npz", allow_pickle=False) as z:
        ix = np.searchsorted(z["inputsTime"], hours[hours < BEGIN_HOUR])
        np.testing.assert_array_equal(z["inputsTime"][ix], hours[hours < BEGIN_HOUR])
        prior = z["last"][ix]
    price = np.array([[float(row[4]) for row in r["candles"]] for r in records]).T
    previous = np.concatenate([prior, price])
    current = full[59::60, :, 3]
    np.testing.assert_allclose(previous, current, rtol=1e-8, atol=1e-9)
    interest, cash = recent(records, price, STOP)
    np.savez_compressed(
        OUTPUT / "hourly.npz",
        names=np.array(NAMES),
        times=np.arange(BEGIN_HOUR, STOP, 3600),
        prices=price,
        interest=interest,
        cash=cash,
    )
    summary = [
        [
            name,
            len(full),
            len(mark),
            len(hours),
            float(np.max(abs(previous[:, j] - current[:, j]))),
            float(overlap_prices[j]),
            float(overlap_mark[j]),
        ]
        for j, name in enumerate(NAMES)
    ]
    with (PRIOR / "rates.csv").open(encoding="utf-8-sig") as f:
        before = [(r["合约"], int(r["毫秒"]), float(r["费率"]), float(r["标记"])) for r in csv.DictReader(f)]
    fees = append_funding(before, rates, NAMES, START, SPEC["追加"], STOP)
    return dates, full, mark, summary, fees


def main(proxy):
    begin = time.monotonic()
    sources = read(PLAN)["inputs"]
    require(
        digest(PLAN) == KEY
        and all(digest(Path(f)) == h for f, h in sources.items())
        and len(NAMES) == SPEC["合约数"]
        and not SPEC["交易"],
        "数据设置变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "model": digest(Path("sim/market_append.py"))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in (old["files"] | old["archive"]).items()),
            "资料发生变化",
        )
        return

    with (
        httpx.Client(proxy=proxy, trust_env=False, timeout=9) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        futures = []
        for i in range(0, len(NAMES), 3):
            pending = [pool.submit(retrieve_episode, client, n) for n in NAMES[i : i + 3]]
            futures.extend(v.result() for v in pending)
    tape = np.stack([v[0] for v in futures], axis=1)
    marks = np.stack([v[1] for v in futures], axis=1)
    dates, tape, marks, match, rates = merge(
        tape, marks, [r for v in futures for r in v[2]], [r[3] for r in futures]
    )
    archive = {str(f.relative_to(OUTPUT)): digest(f) for f in sorted((OUTPUT / "quotes").glob("*/*.json"))}
    require(len(archive) == len(NAMES) * (2 * len(range(START, STOP, PERIOD)) + 1), "公开接收记录不全")
    archive.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "raw").glob("*/*.json")})
    write_csv(
        OUTPUT / "hours.csv",
        ["合约", "分钟数", "标记数", "对齐小时", "小时偏差", "成交偏差", "标记偏差"],
        match,
    )
    write_csv(OUTPUT / "rates.csv", ["合约", "毫秒", "费率", "标记"], rates)
    np.savez_compressed(OUTPUT / "minutes.npz", time=dates, names=np.array(NAMES), tape=tape, mark=marks)
    files = {f: digest(OUTPUT / f) for f in ("hours.csv", "rates.csv", "minutes.npz", "hourly.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "archive": archive,
            "elapsed": time.monotonic() - begin,
            "names": len(NAMES),
            "rates": len(rates),
        },
    )
    print("市场数据核对", tape.shape, marks.shape, len(archive), time.monotonic() - begin)


if __name__ == "__main__":
    main(sys.argv[1])
