from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_family_context import ROOT as OBSERVATIONS
from forward_public_inputs import NAMES, VENUES, now, request
from pilot_fresh_market import OUTPUT as PRIOR
from pilot_fresh_market import mark_price
from pressure_audit import HOME
from pressure_forward_market import frame

from microstructure.funding import read_rates
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.market_append import append_funding, append_market
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "current-hours-228"
PLAN = OUTPUT.with_suffix(".json")
KEY = "7093cdf24d734846299717941c13c90b5b1a4556ad5e428da28fff8d3f0a4207"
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


def merge(tape, marks, rates):
    observed = OBSERVATIONS / str(SPEC["资料时点"])
    packet = read(observed / "forecast.json")
    require(
        not packet["researchOnly"]
        and packet["paper"]
        and packet["known"] < SPEC["资料时点"] * 1000
        and packet["series"] == digest(observed / "observations.npz"),
        "时点登记缺失",
    )
    with np.load(PRIOR / "minutes.npz", allow_pickle=False) as past:
        dates, full, mark, overlap_prices, overlap_mark = append_market(
            past, np.arange(START, STOP, 60), tape, marks, NAMES, START, SPEC["追加"], STOP, SPEC["单位"]
        )
    require(dates[0] == SPEC["旧起点"] and STOP == SPEC["资料时点"] - 3600, "接续范围错误")
    with np.load(observed / "observations.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["names"], NAMES)
        hours = dates[::60]
        ix = np.searchsorted(z["inputsTime"], hours)
        np.testing.assert_array_equal(z["inputsTime"][ix], hours)
        previous = z["last"][ix]
        current = full[59::60, :, 3]
        np.testing.assert_allclose(current, previous, rtol=1e-8, atol=1e-9)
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
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = []
        for i in range(0, len(NAMES), 2):
            pending = [pool.submit(instrument, client, n) for n in NAMES[i : i + 2]]
            futures.extend(v.result() for v in pending)
    tape = np.stack([v[0] for v in futures], axis=1)
    marks = np.stack([v[1] for v in futures], axis=1)
    dates, tape, marks, match, rates = merge(tape, marks, [r for v in futures for r in v[2]])
    archive = {str(f.relative_to(OUTPUT)): digest(f) for f in sorted((OUTPUT / "quotes").glob("*/*.json"))}
    require(len(archive) == len(NAMES) * (2 * len(range(START, STOP, PERIOD)) + 1), "公开接收记录不全")
    write_csv(
        OUTPUT / "hours.csv",
        ["合约", "分钟数", "标记数", "对齐小时", "小时偏差", "成交偏差", "标记偏差"],
        match,
    )
    write_csv(OUTPUT / "rates.csv", ["合约", "毫秒", "费率", "标记"], rates)
    np.savez_compressed(OUTPUT / "minutes.npz", time=dates, names=np.array(NAMES), tape=tape, mark=marks)
    files = {f: digest(OUTPUT / f) for f in ("hours.csv", "rates.csv", "minutes.npz")}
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
