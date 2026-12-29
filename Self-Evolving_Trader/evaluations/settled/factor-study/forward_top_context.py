from __future__ import annotations

import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx
import numpy as np
from forward_public_inputs import HOME, HOUR, NAMES, VENUES, now, request, rules
from forward_public_signal import ROOT as PREVIOUS
from forward_public_signal import blocks, combine_tape, verified
from fresh_trial import ANCHOR, DEST, REFERENCE, coverage, prior, source_view
from pilot_recent_history import BASE, sources
from pressure_forward_rotation import risk_at
from pressure_recent_replay import allocation
from pressure_recent_sources import BEGIN, STOP, TRIGGERS, decide, directions
from pressure_supplement import ALIAS

from microstructure.funding import read_rates
from microstructure.history import closed_rows
from microstructure.position_rest import COLUMNS, align
from sim.basket import readonly
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

PLAN = HOME / "forward-top-161.json"
KEY = "838c51ff06db9275c85dba237a743f819922a16ce3e30dbacb231ad98f543161"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/forward-top-161")
T = SPEC["时点"]
EARLY = SPEC["前期"]
START = EARLY - HOUR
END = T - HOUR


def check():
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()),
        "研究输入变化",
    )
    require(START < END and END - START <= 40 * HOUR and len(NAMES) == 20, "观察区间变化")
    verified(EARLY)


def fetch(client, name, spot):
    path = ROOT / "raw" / (name + ".json")
    if path.exists():
        return read(path)
    args = {"symbol": name, "startTime": START * 1000, "endTime": END * 1000 - 1}
    spot_name = ALIAS.get(name, name)
    cash = (
        request(client, VENUES["spot"] + "/klines", {**args, "symbol": spot_name, "interval": "1h"})
        if spot_name in spot
        else []
    )
    candles = request(client, VENUES["perp"] + "/klines", {**args, "interval": "1h"})
    rates = request(client, VENUES["perp"] + "/fundingRate", args)
    values = {
        k: request(
            client,
            "https://fapi.binance.com/futures/data/" + k,
            {**args, "startTime": (START - 300) * 1000, "period": "5m", "limit": 500},
        )
        for k in COLUMNS
    }
    row = {
        "symbol": name,
        "spot": spot_name,
        "cash": cash,
        "candles": candles,
        "rates": rates,
        "interest": values,
        "received": now(),
    }
    require(END * 1000 <= row["received"] < T * 1000, "小时信息迟到")
    frozen(path, row)
    return row


def cache(state, raw):
    root = ROOT / "cache"
    root.mkdir(exist_ok=True)
    require(root.resolve() != state.resolve(), "不能合并研究副本与行情库")
    saved = read(state / "quotes.json")
    frozen(root / "quotes.json", {k: saved[k] for k in ("fixed", "rules")})
    for file in ("bars-1h.sqlite3", "funding.sqlite3"):
        if not (root / file).exists():
            with closing(readonly(state / file)) as src, closing(sqlite3.connect(root / file)) as dst:
                src.backup(dst)
    with (
        closing(sqlite3.connect(root / "bars-1h.sqlite3")) as db,
        closing(sqlite3.connect(root / "funding.sqlite3")) as funding,
    ):
        for name, item in zip(NAMES, raw, strict=True):
            require(
                item["symbol"] == name and END * 1000 <= item["received"] < T * 1000, "行情时间或标的变化"
            )
            bars = list(closed_rows(item["candles"], HOUR, START, END))
            require([r[0] for r in bars] == list(range(START, END, HOUR)), "合约行情不全")
            db.executemany(
                "insert or ignore into bars values(?,?,?,?,?,?,?,?,?,?,?,?)",
                [("binance", name, "1h", *r) for r in bars],
            )
            fees = read_rates(item["rates"], {name}, START * 1000, END * 1000)
            funding.executemany("insert or ignore into payments values(?,?,?,?)", fees)
        for connection in (db, funding):
            connection.commit()
            connection.execute("pragma wal_checkpoint(truncate)")
    return root


def extend(raw, close):
    h = (END - START) // HOUR
    changes = np.full((h, len(NAMES), 6), np.nan)
    observations = np.full((h, len(NAMES), 2), np.nan)
    for j, item in enumerate(raw):
        aligned = align(item["interest"], START, END).reshape(h, 12, 6)
        good = (aligned > 0) & np.isfinite(aligned)
        count = good.sum(1)
        require((count[:, [0, 2, 3, 4]] >= 8).all(), "有效持仓观测不足")
        changes[:, j] = np.where(
            count >= 8, np.log(np.where(good, aligned, 1.0)).sum(1) / np.maximum(count, 1), np.nan
        )
        for row in item["cash"]:
            index = (int(row[0]) // 1000 - START) // HOUR
            require(
                0 <= index < h
                and row[0] == (START + index * HOUR) * 1000
                and np.isnan(observations[index, j, 0]),
                "现货时间不符",
            )
            px = float(row[4]) * (1 if item["spot"] == item["symbol"] else 1000)
            if float(row[7]) > 0 and abs(np.log(px / close[index, j])) <= 0.5:
                observations[index, j] = float(row[7]), float(row[10])
    return changes, observations


def context(state, raw):
    anchor = SPEC["锚点"]
    base, _ = sources(state, anchor)
    p0 = base[0].panel
    history = [STOP + HOUR, *range(BASE, anchor + 1, HOUR)]
    pair, _ = coverage(p0, anchor, (ANCHOR - int(p0.time[0])) // HOUR - 44, TRIGGERS + history)
    view, btc = source_view(state, read(DEST / "trial.json"), T)
    p = view.panel
    n = (T - anchor) // HOUR
    new = (T - EARLY) // HOUR
    np.testing.assert_array_equal(p.close[:-n], p0.close)
    require(tuple(p.symbols) == NAMES and p.time[-1] == T - 2 * HOUR, "标的与输入截止不符")
    saved, cash, days = blocks(EARLY, p.close[-n:-new])
    latest, amount = extend(raw, p.close[-new:])
    funding = np.concatenate([base[2], saved, latest])
    spot = np.concatenate([base[4], cash, amount])
    delta = np.concatenate([saved, latest])
    pairs = np.concatenate([pair, delta[:, :, 3] - delta[:, :, 4]])
    clock = np.arange(BEGIN - 5 * HOUR, T + HOUR, HOUR)
    weights = directions(pairs, view, btc, prior(DEST, REFERENCE), clock)
    np.testing.assert_allclose(weights[:-n], base[1], atol=1e-8, rtol=0)
    choices = decide(view, weights, funding, spot, len(clock))
    target, _, _ = allocation((view, weights, funding, None, spot, None, choices), 52, 0, len(clock) - 5)
    previous = read(PREVIOUS / str(EARLY) / "history.json")
    require(previous["issued"] < EARLY * 1000, "历史决策不及时")
    np.testing.assert_allclose(target[-new - 26 : -new], previous["data"]["targets"], atol=1e-8, rtol=0)
    return {
        "targets": target[-26:].tolist(),
        "observed": funding[-50:, :, [0, 2, 3, 4]].tolist(),
        "warnings": risk_at(T, p.close[-25:])["8"]["flag"],
        "spot": (np.isfinite(spot[-24:, :, 0]) & (spot[-24:, :, 0] > 0)).sum(0).tolist(),
        "days": days,
        "cutoff": int(p.time[-1] + HOUR),
    }


def verify():
    check()
    proof = read(ROOT / "history.json")
    require(proof["plan"] == KEY and proof["script"] == digest(Path(__file__)), "预备版本不符")
    require(proof["issued"] < T * 1000 and proof["data"]["cutoff"] == END, "准备时间变化")
    require(all(digest(ROOT / f) == v for f, v in proof["files"].items()), "封存行情变化")
    return proof


def main(state, proxy):
    check()
    if not (ROOT / "history.json").exists():
        require(END * 1000 <= now() < T * 1000, "整点前准备区间已过")
        ROOT.mkdir(exist_ok=True, parents=True)
        with httpx.Client(timeout=8, trust_env=False, proxy=proxy) as client:
            terms, active = rules(client)
            with ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(lambda name: fetch(client, name, active), NAMES))
            prefix = cache(state, rows)
            data = context(prefix, rows)
            bars = combine_tape(client, T - 25 * HOUR, END)
        np.savez_compressed(ROOT / "previous.npz", bars=bars)
        files = {str(f.relative_to(ROOT)): digest(f) for f in (ROOT / "raw").glob("*.json")}
        require(len(files) == 20, "原始记录不完整")
        files["previous.npz"] = digest(ROOT / "previous.npz")
        issued = now()
        require(issued < T * 1000, "整点前预备未完成")
        frozen(
            ROOT / "history.json",
            {
                "paper": True,
                "plan": KEY,
                "files": files,
                "script": digest(Path(__file__)),
                "issued": issued,
                "data": data,
                "terms": terms,
            },
        )
    proof = verify()
    print(
        "核验通过", proof["issued"], len(proof["files"]), len(proof["terms"]), len(proof["data"]["targets"])
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
