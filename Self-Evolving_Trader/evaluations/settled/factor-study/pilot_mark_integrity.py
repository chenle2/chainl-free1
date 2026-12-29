from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
import numpy as np
from forward_public_inputs import VENUES, now, request
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.mark_integrity import missing_runs, reconcile, valid_price
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "mark-integrity-194"
PLAN = OUTPUT.with_suffix(".json")
KEY = "732256a7fd9ef2c237ad53141d4cf78f840edd48ae075c77785b80002d646a1e"
SPEC = read(PLAN)["design"]


def independent(proxy, start, stop):
    file = OUTPUT / "public.json"
    if not file.exists():
        params = {
            "symbol": SPEC["合约"],
            "startTime": start * 1000,
            "endTime": stop * 1000 - 1,
            "limit": (stop - start) // 60,
            "interval": "1m",
        }
        with httpx.Client(proxy=proxy, trust_env=False, timeout=8) as web:
            marks = request(web, VENUES["perp"] + "/markPriceKlines", params)
            trades = request(web, VENUES["perp"] + "/klines", params)
        frozen(file, {"params": params, "marks": marks, "trades": trades, "received": now()})
    record = read(file)
    require(
        record["params"]["startTime"] == start * 1000 and record["params"]["endTime"] == stop * 1000 - 1,
        "公开取价区间错误",
    )
    return record["marks"], record["trades"]


def audit(blocks):
    summary = []
    gaps = []
    for key, s in blocks.items():
        stamps = (s["clock"][:, None] + np.arange(60) * 60).reshape(-1)
        close = s["tape"][:, :, :, 0]
        positive = np.isfinite(close) & (close > 0)
        valid = valid_price(s["mark"])
        available = (s["tape"][:, :, :, 1:3] > 0).any(axis=-1)
        missing = positive & ~valid
        summary.append(
            [
                *key,
                positive.sum(),
                valid.sum(),
                missing.sum(),
                (missing & available).sum(),
                missing.any(2).sum(),
            ]
        )
        for a, b in s["ranges"]:
            for j, name in enumerate(s["symbols"][a]):
                require((s["symbols"][a:b, j] == name).all(), "同月列标的变化")
                mask = missing[a:b, :, j].ravel()
                if not mask.any():
                    continue
                periods = stamps[a * 60 : b * 60]
                for left, right, n in missing_runs(periods, mask):
                    selected = (periods >= left) & (periods <= right)
                    active = available[a:b, :, j].ravel()[selected].sum()
                    gaps.append([*key, name, left, right, n, active])
    return summary, gaps


def main(proxy):
    started = time.monotonic()
    sources = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in sources.items()), "输入依据变化")
    cert = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/mark_integrity.py"))}
    path = OUTPUT / "proof.json"
    if path.exists():
        old = read(path)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "归档修改",
        )
        return
    blocks = load_verified(sources[str(CACHE / "proof.json")], 4)
    summary, gaps = audit(blocks)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUTPUT / "coverage.csv",
        ["年份", "名单", "交易价有效", "标记有效", "交易价有而标记缺失", "其中有成交", "涉及时点"],
        summary,
    )
    write_csv(
        OUTPUT / "gaps.csv", ["年份", "名单", "合约", "起点", "最后时点", "缺口分钟", "有成交分钟"], gaps
    )
    t = SPEC["时点"]
    radius = SPEC["前后分钟"]
    start, end = t - radius * 60, t + (radius + 1) * 60
    key = tuple(SPEC["清单"])
    s = blocks[key]
    hours = np.arange(start, end, 60)
    h = (hours - s["clock"][0]) // 3600
    m = (hours % 3600) // 60
    col = np.flatnonzero(s["symbols"][h[0]] == SPEC["合约"])
    require(len(col) == 1 and (s["symbols"][h, col[0]] == SPEC["合约"]).all(), "对照标的异常")
    j = col[0]
    marks, trades = independent(proxy, start, end)
    rows = reconcile(hours, s["mark"][h, m, j], s["tape"][h, m, j, 0], marks, trades)
    write_csv(
        OUTPUT / "check.csv",
        ["时点", "原标记有效", "独立标记存在", "独立标记有效", "标记一致", "独立成交存在", "成交收盘一致"],
        rows,
    )
    files = {k: digest(OUTPUT / k) for k in ("gaps.csv", "coverage.csv", "public.json", "check.csv")}
    frozen(path, {**cert, "files": files, "periods": len(gaps), "elapsed": time.monotonic() - started})
    print("缺失区间", len(gaps), sum(r[4] for r in summary), "风险分钟", rows[radius])


if __name__ == "__main__":
    main(sys.argv[1])
