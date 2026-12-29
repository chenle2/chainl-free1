from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from forward_family_context import ROOT as OBSERVATIONS
from forward_public_inputs import NAMES, VENUES, now, request
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME
from pressure_forward_market import frame

from microstructure.funding import read_rates
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "current-flow-212"
PLAN = OUTPUT.with_suffix(".json")
KEY = "f1b1cc816f3baa45dc7bfd4500a2cf83d50c3e158a97caad1a21a72ce60c87ff"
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


def mark_price(rows, a, b):
    stamps = np.arange(a, b, 60)
    np.testing.assert_array_equal([int(r[0]) for r in rows], stamps * 1000)
    np.testing.assert_array_equal([int(r[6]) for r in rows], stamps * 1000 + 59999)
    values = np.asarray([r[1:5] for r in rows], dtype=float)
    require(
        np.isfinite(values).all()
        and (values > 0).all()
        and np.all(values[:, 2] <= values[:, [0, 3]].min(1))
        and np.all(values[:, 1] >= values[:, [0, 3]].max(1)),
        "标记价格缺失或顺序错误",
    )
    return values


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


def compare(block, tape, mark):
    require(block["clock"][-1] == START and SPEC["追加"] - START == 3600, "历史拼接时点不同")
    require(tuple(block["symbols"][-1]) == NAMES, "缓存标的顺序变化")
    np.testing.assert_allclose(tape[:60, :, 3:], block["tape"][-1], atol=SPEC["单位"], rtol=1e-9)
    np.testing.assert_allclose(mark[:60], block["mark"][-1], atol=1e-8, rtol=1e-10)
    path = OBSERVATIONS / str(SPEC["资料时点"]) / "observations.npz"
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["names"], NAMES)
        dates = np.arange(START, STOP, 3600)
        k = np.searchsorted(z["inputsTime"], dates)
        np.testing.assert_array_equal(z["inputsTime"][k], dates)
        previous = z["last"][k]
        current = tape[59::60, :, 3]
        np.testing.assert_allclose(previous, current, rtol=1e-8, atol=1e-9)
    rows = []
    for j, name in enumerate(NAMES):
        rows.append(
            [
                name,
                len(tape),
                len(mark),
                len(dates),
                np.max(abs(previous[:, j] - current[:, j])),
                np.max(abs(tape[:60, j, 3] - block["tape"][-1, :, j, 0])),
                np.max(abs(mark[:60, j] - block["mark"][-1, :, j])),
            ]
        )
    return rows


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
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in (old["files"] | old["archive"]).items()),
            "资料发生变化",
        )
        return
    block = load_verified(sources[str(CACHE / "proof.json")], 4)[2026, 0]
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
    match = compare(block, tape, marks)
    rates = [r for v in futures for r in v[2]]
    archive = {str(f.relative_to(OUTPUT)): digest(f) for f in sorted((OUTPUT / "quotes").glob("*/*.json"))}
    require(len(archive) == len(NAMES) * (2 * len(range(START, STOP, PERIOD)) + 1), "公开接收记录不全")
    write_csv(
        OUTPUT / "hours.csv",
        ["合约", "分钟数", "标记数", "对齐小时", "小时偏差", "成交偏差", "标记偏差"],
        match,
    )
    write_csv(OUTPUT / "rates.csv", ["合约", "毫秒", "费率", "标记"], rates)
    np.savez_compressed(
        OUTPUT / "minutes.npz", time=np.arange(START, STOP, 60), names=np.array(NAMES), tape=tape, mark=marks
    )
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
