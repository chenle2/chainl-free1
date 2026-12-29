from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from forward_public_inputs import HOUR, NAMES, VENUES, now, request, rules
from forward_public_signal import ROOT as PREVIOUS
from forward_public_signal import blocks, combine_tape, verified
from fresh_trial import ANCHOR, DEST, REFERENCE, coverage, prior, source_view
from pilot_recent_history import BASE, sources
from pressure_audit import HOME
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

PLAN = HOME / "forward-margin-183.json"
KEY = "c5a26dddec3e223a5eb96cbba921441abb4ebfec4655c719de45bf3757c3e4da"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/forward-margin-183")
PREVIOUS_HOUR = SPEC["前期"]
BEGIN_HOUR = PREVIOUS_HOUR - HOUR


@dataclass(frozen=True)
class Window:
    t: int

    @property
    def end(self):
        return self.t - HOUR

    @property
    def path(self):
        return ROOT / str(self.t)

    @property
    def observe(self):
        return self.t + 60 * SPEC["观察分钟"]

    @property
    def price(self):
        return self.t + 60 * SPEC["定价分钟"]

    @property
    def action(self):
        return self.t + 60 * SPEC["执行分钟"]

    def check(self):
        require(digest(PLAN) == KEY and self.t in SPEC["时点"] and SPEC["实盘"] is False, "预登记时点有误")
        require(BEGIN_HOUR < self.end <= BEGIN_HOUR + 40 * HOUR and len(NAMES) == 20, "数据范围有误")
        require(all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "登记依据有变化")
        verified(PREVIOUS_HOUR)


def fetch(window, client, name, spot):
    path = window.path / "raw" / f"{name}.json"
    if not path.exists():
        args = {"symbol": name, "startTime": BEGIN_HOUR * 1000, "endTime": window.end * 1000 - 1}
        pair = ALIAS.get(name, name)
        cash = (
            request(client, VENUES["spot"] + "/klines", {**args, "symbol": pair, "interval": "1h"})
            if pair in spot
            else []
        )
        candles = request(client, VENUES["perp"] + "/klines", {**args, "interval": "1h"})
        rates = request(client, VENUES["perp"] + "/fundingRate", args)
        account = {**args, "startTime": (BEGIN_HOUR - 300) * 1000, "period": "5m", "limit": 500}
        metrics = {k: request(client, "https://fapi.binance.com/futures/data/" + k, account) for k in COLUMNS}
        received = now()
        require(window.end * 1000 <= received < window.t * 1000, "小时行情接收时间越界")
        frozen(
            path,
            {
                "symbol": name,
                "spot": pair,
                "cash": cash,
                "candles": candles,
                "rates": rates,
                "interest": metrics,
                "received": received,
            },
        )
    item = read(path)
    require(
        item["symbol"] == name and window.end * 1000 <= item["received"] < window.t * 1000, "小时资料不匹配"
    )
    return item


def market_copy(window, state, records):
    root = window.path / "cache"
    root.mkdir(exist_ok=True)
    require(root.resolve() != state.resolve(), "研究数据副本位置不正确")
    file = root / "quotes.json"
    if not file.exists():
        quotes = read(state / "quotes.json")
        frozen(file, {k: quotes[k] for k in ("fixed", "rules")})
    for name in ("bars-1h.sqlite3", "funding.sqlite3"):
        if not (root / name).exists():
            with (
                closing(readonly(state / name)) as src,
                closing(sqlite3.connect(root / (name + ".tmp"))) as dst,
            ):
                src.backup(dst)
            (root / (name + ".tmp")).rename(root / name)
    with (
        closing(sqlite3.connect(root / "bars-1h.sqlite3")) as bars,
        closing(sqlite3.connect(root / "funding.sqlite3")) as fees,
    ):
        for name, item in zip(NAMES, records, strict=True):
            rows = list(closed_rows(item["candles"], HOUR, BEGIN_HOUR, window.end))
            require([r[0] for r in rows] == list(range(BEGIN_HOUR, window.end, HOUR)), "整点序列有缺口")
            bars.executemany(
                "insert or ignore into bars values(?,?,?,?,?,?,?,?,?,?,?,?)",
                [("binance", name, "1h", *r) for r in rows],
            )
            charges = read_rates(item["rates"], {name}, BEGIN_HOUR * 1000, window.end * 1000)
            fees.executemany("insert or ignore into payments values(?,?,?,?)", charges)
        for db in (bars, fees):
            db.commit()
            db.execute("pragma wal_checkpoint(truncate)")
    return root


def recent(records, close, end):
    count = (end - BEGIN_HOUR) // HOUR
    hourly = np.full((count, len(NAMES), 6), np.nan)
    spot = np.full((count, len(NAMES), 2), np.nan)
    for j, item in enumerate(records):
        obs = align(item["interest"], BEGIN_HOUR, end).reshape(count, 12, 6)
        usable = (obs > 0) & np.isfinite(obs)
        n = usable.sum(1)
        require((n[:, [0, 2, 3, 4]] >= 8).all(), "持仓数据覆盖不足")
        hourly[:, j] = np.where(n >= 8, np.log(np.where(usable, obs, 1.0)).sum(1) / np.maximum(1, n), np.nan)
        for r in item["cash"]:
            i = (int(r[0]) // 1000 - BEGIN_HOUR) // HOUR
            require(
                0 <= i < count and r[0] == (BEGIN_HOUR + i * HOUR) * 1000 and np.isnan(spot[i, j, 0]),
                "现货行情重复或错位",
            )
            px = float(r[4]) * (1 if item["symbol"] == item["spot"] else 1000)
            if float(r[7]) > 0 and abs(np.log(px / close[i, j])) <= 0.5:
                spot[i, j] = float(r[7]), float(r[10])
    return hourly, spot


def context(window, state, raw):
    anchor = SPEC["锚点"]
    base, _ = sources(state, anchor)
    first = base[0].panel
    earlier = [STOP + HOUR, *range(BASE, anchor + 1, HOUR)]
    pair, _ = coverage(first, anchor, (ANCHOR - int(first.time[0])) // HOUR - 44, TRIGGERS + earlier)
    view, btc = source_view(state, read(DEST / "trial.json"), window.t)
    panel = view.panel
    n = (window.t - anchor) // HOUR
    incoming = (window.t - PREVIOUS_HOUR) // HOUR
    np.testing.assert_array_equal(panel.close[:-n], first.close)
    require(tuple(panel.symbols) == NAMES and panel.time[-1] + HOUR == window.end, "币种或时点变化")
    old, cash, days = blocks(PREVIOUS_HOUR, panel.close[-n:-incoming])
    updated, turnover = recent(raw, panel.close[-incoming:], window.end)
    interest = np.concatenate([base[2], old, updated])
    spot = np.concatenate([base[4], cash, turnover])
    new = np.concatenate([old, updated])
    spread = np.concatenate([pair, new[:, :, 3] - new[:, :, 4]])
    times = np.arange(BEGIN - 5 * HOUR, window.t + HOUR, HOUR)
    weights = directions(spread, view, btc, prior(DEST, REFERENCE), times)
    np.testing.assert_allclose(weights[:-n], base[1], atol=1e-8, rtol=0)
    choices = decide(view, weights, interest, spot, len(times))
    target, _, _ = allocation((view, weights, interest, None, spot, None, choices), 52, 0, len(times) - 5)
    ref = read(PREVIOUS / str(PREVIOUS_HOUR) / "history.json")
    require(ref["issued"] < PREVIOUS_HOUR * 1000, "历史资料迟到")
    np.testing.assert_allclose(target[-incoming - 26 : -incoming], ref["data"]["targets"], atol=1e-8, rtol=0)
    return {
        "targets": target[-26:].tolist(),
        "observed": interest[-50:, :, [0, 2, 3, 4]].tolist(),
        "warnings": risk_at(window.t, panel.close[-25:])["8"]["flag"],
        "spot": (np.isfinite(spot[-24:, :, 0]) & (spot[-24:, :, 0] > 0)).sum(0).tolist(),
        "days": days,
        "cutoff": int(panel.time[-1] + HOUR),
    }


def history(window):
    window.check()
    record = read(window.path / "history.json")
    require(
        record["paper"] is True and record["plan"] == KEY and record["script"] == digest(Path(__file__)),
        "资料版本不匹配",
    )
    require(
        record["t"] == window.t
        and record["issued"] < window.t * 1000
        and record["data"]["cutoff"] == window.end,
        "预备时点有误",
    )
    require(all(digest(window.path / k) == v for k, v in record["files"].items()), "预备行情发生变化")
    return record


def prepare(window, state, proxy):
    window.check()
    if not (window.path / "history.json").exists():
        require(window.end * 1000 <= now() < window.t * 1000, "非预备时段")
        window.path.mkdir(parents=True, exist_ok=True)
        with httpx.Client(proxy=proxy, timeout=8, trust_env=False) as client:
            terms, spot = rules(client)
            with ThreadPoolExecutor(max_workers=2) as pool:
                raw = list(pool.map(lambda n: fetch(window, client, n, spot), NAMES))
            cache = market_copy(window, state, raw)
            data = context(window, cache, raw)
            bars = combine_tape(client, window.t - 25 * HOUR, window.end)
        material = window.path / "previous.npz"
        if not material.exists():
            np.savez_compressed(material, bars=bars)
        with np.load(material, allow_pickle=False) as record:
            np.testing.assert_array_equal(record["bars"], bars)
        files = {str(f.relative_to(window.path)): digest(f) for f in (window.path / "raw").glob("*.json")}
        require(len(files) == len(NAMES), "原始行情缺项")
        files[material.name] = digest(material)
        issued = now()
        require(issued < window.t * 1000, "准备时间越界")
        frozen(
            window.path / "history.json",
            {
                "plan": KEY,
                "t": window.t,
                "paper": True,
                "script": digest(Path(__file__)),
                "issued": issued,
                "files": files,
                "terms": terms,
                "data": data,
            },
        )
    result = history(window)
    print(
        "整点前冻结",
        window.t,
        result["issued"],
        len(result["terms"]),
        len(result["data"]["targets"]),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    prepare(Window(int(sys.argv[1])), Path(sys.argv[2]), sys.argv[3])
