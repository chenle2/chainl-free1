from __future__ import annotations
import math
from pathlib import Path
import time
import sys
import os
import httpx
from concurrent.futures import ThreadPoolExecutor
from sim.group_ledger import read, frozen
from sim.attribution import account, midpoint
from sim.trader_view import known_positions
from sim.regime_observation import digest
from decision_clock import write_table, bjt, HOUR, SOURCE, DESK
from family_report import ROOT
from live_inputs import request

OUT = DESK / "valuation-reference"
OBS = ROOT.parents[1] / "observations"
TRIAL = SOURCE / "trial.json"
M = read(TRIAL)
LIMIT = M["end"]
FIRST = M["start"]


def material(stop):
    placement = OBS / str(stop + HOUR)
    records = {}
    if stop + HOUR < LIMIT and (placement / "receipt.json").exists():
        receipt = read(placement / "receipt.json")
        info = read(placement / "issued.json")
        assert receipt["sha256"] == digest(placement / "issued.json")
        for s in M["symbols"]:
            f = placement / (s + ".json")
            assert info["sha256"][f.name] == digest(f)
            records[s] = read(f)["klines"]
    else:
        assert time.time() >= stop
        last = OUT / "klines" / str(stop)
        last.mkdir(exist_ok=True, parents=True)
        with httpx.Client(
            proxy=os.environ.get("CHAINL_MARKET_PROXY"), timeout=12.0, trust_env=False
        ) as client:

            def capture(sym):
                f = last / (sym + ".json")
                if not f.exists():
                    rows = request(
                        client,
                        "/fapi/v1/klines",
                        dict(
                            symbol=sym,
                            interval="1h",
                            startTime=(FIRST - HOUR) * 1000,
                            endTime=stop * 1000 - 1,
                            limit=20,
                        ),
                    )
                    assert len(rows) == 1 + (stop - FIRST) // HOUR and int(rows[-1][6]) == stop * 1000 - 1
                    frozen(
                        f,
                        dict(
                            pair=sym,
                            start=FIRST - HOUR,
                            end=stop,
                            received=time.time_ns() // 1000000,
                            klines=rows,
                        ),
                    )
                return read(f)["klines"]

            with ThreadPoolExecutor(max_workers=2) as threads:
                records = dict(zip(M["symbols"], threads.map(capture, M["symbols"]), strict=True))
    bars = {}
    for sym, values in records.items():
        lookup = {int(r[0]) // 1000: r for r in values}
        series = []
        for stamp in range(FIRST - HOUR, stop, HOUR):
            row = lookup[stamp]
            assert int(row[0]) == stamp * 1000 and int(row[6]) + 1 == (stamp + HOUR) * 1000
            assert float(row[1]) > 0 and float(row[4]) > 0
            series.append([stamp, float(row[1]), float(row[4])])
        bars[sym] = series
    return bars


def record(stop):
    assert FIRST < stop <= LIMIT and (stop - FIRST) % HOUR == 0
    bars = material(stop)
    folder = OUT / str(stop)
    path = folder / "bars.json"
    if not path.exists():
        frozen(
            path,
            dict(asof=time.time_ns() // 1000000, through=stop, source="binance-perp-klines-1h", bars=bars),
        )
    raw = read(path)
    assert raw["bars"] == bars and raw["through"] == stop and raw["asof"] >= stop * 1000
    print(stop, len(bars), len(bars[M["symbols"][0]]), digest(path))


def confirm(t, folder):
    f = folder / "bars.json"
    raw = read(f)
    assert raw["through"] == t and raw["asof"] >= t * 1000
    assert set(raw["bars"]) == set(M["symbols"])
    records = {name: {row[0]: (row[1], row[2]) for row in values} for name, values in raw["bars"].items()}
    sources = {str(f): digest(f), str(TRIAL): digest(TRIAL)}
    prior = OBS / str(t + HOUR if t == 1798369200 else min(t, LIMIT - HOUR))
    spec = read(prior / "issued.json")
    assert read(prior / "receipt.json")["sha256"] == digest(prior / "issued.json")
    matched = 0
    for sym in M["symbols"]:
        source = prior / (sym + ".json")
        assert digest(source) == spec["sha256"][source.name]
        sources[str(source)] = digest(source)
        for row in read(source)["klines"]:
            stamp = int(row[0]) // 1000
            if stamp not in records[sym]:
                continue
            assert records[sym][stamp] == (float(row[1]), float(row[4]))
            matched += 1
    assert matched >= 20 * ((t - FIRST) // HOUR - 1)
    return records, sources, matched


def direction(value):
    return int(value > 0) - int(value < 0)


def main(t):
    directory = OUT / str(t)
    bars, sources, matched = confirm(t, directory)
    quotes = {}
    for k in range(FIRST, t + 1, HOUR):
        f = SOURCE / f"events/{k}/before.json"
        sources[str(f)] = digest(f)
        quotes[k] = read(f)
    accounts = {k: read(SOURCE / k / "paper.json") for k in M["versions"]}
    stamp = SOURCE / f"audits/{t}.json"
    sources[str(stamp)] = digest(stamp)
    signs = []
    prices = []
    pnl = []
    for begin in range(FIRST, t, HOUR):
        final = begin + HOUR
        group = []
        gaps = {}
        for sym in M["symbols"]:
            start = midpoint(quotes[begin][sym])
            end = midpoint(quotes[final][sym])
            previous = bars[sym][begin - HOUR][1]
            opening, close = bars[sym][begin]
            changes = [end / start - 1.0, close / previous - 1.0, close / opening - 1.0]
            ages = [m - quotes[m][sym]["E"] / 1000.0 for m in [begin, final]]
            assert 0 <= min(ages) <= max(ages) < 120.0
            group.append(changes)
            gaps[sym] = previous - start, close - end
            prices.append(
                [
                    bjt(begin),
                    sym,
                    *ages,
                    start,
                    end,
                    previous,
                    opening,
                    close,
                    *[v * 100 for v in changes],
                    int(direction(changes[0]) != direction(changes[1])),
                ]
            )
        values = [list(v) for v in zip(*group, strict=True)]
        flags = [sum(x > 0 for x in col) for col in values]
        signs.append(
            [
                bjt(begin),
                bjt(final),
                *flags,
                *[100 * math.fsum(col) / len(col) for col in values],
                sum(direction(r[0]) != direction(r[1]) for r in group),
            ]
        )
        for uid, state in accounts.items():
            details, entry = account(SOURCE / uid, state, begin, final, quotes[begin], quotes[final])
            assert entry.missing == 0 and len(details) == 20
            old, _ = known_positions(state["trades"], M["symbols"], begin)
            current, _ = known_positions(state["trades"], M["symbols"], final)
            adjustment = math.fsum(current[s] * dy - old[s] * dx for s, (dx, dy) in gaps.items())
            direct = entry.price_pnl + entry.spread
            alternative = direct + adjustment
            assert abs(direct - entry.spread - entry.fee - entry.funding - entry.reserve - entry.net) < 1.0e-6
            calc = math.fsum(
                current[s] * bars[s][begin][1] - old[s] * bars[s][begin - HOUR][1] for s in M["symbols"]
            )
            trades = [r for r in state["trades"] if begin * 1000 <= r["ts"] < final * 1000]
            calc -= math.fsum(r["price"] * r["quantity"] for r in trades)
            assert abs(calc + entry.spread - alternative) < 1.0e-6
            pnl.append(
                [
                    uid,
                    bjt(begin),
                    direct,
                    alternative,
                    adjustment,
                    entry.net,
                    int(direction(direct) != direction(alternative)),
                ]
            )
    assert len(prices) == 20 * len(signs) and len(pnl) == 18 * len(signs)
    checks = dict(
        [
            write_table(directory, stem, cols, rows)
            for stem, cols, rows in [
                (
                    "breadth",
                    "开始北京时间 结束北京时间 估值盘口上涨数 相邻收盘上涨数 本根开收上涨数 盘口平均涨跌百分比 收盘平均涨跌百分比 开收平均涨跌百分比 盘口与收盘方向不一致数",
                    signs,
                ),
                (
                    "instruments",
                    "开始北京时间 合约 起点提前秒 终点提前秒 初始中间价 期末中间价 前收盘价 开盘价 收盘价 盘口涨跌百分比 收盘涨跌百分比 开收涨跌百分比 盘口与收盘不同向",
                    prices,
                ),
                (
                    "sensitivity",
                    "策略 开始北京时间 原中间价损益 仅以收盘替换端点后的价格损益 价格项变化 原账本净收益 价格项变号",
                    pnl,
                ),
            ]
        ]
    )
    frozen(
        directory / "verified.json",
        dict(
            through=t,
            trial=digest(TRIAL),
            inputs=sources,
            program=digest(Path(__file__)),
            tables=checks,
            matched=matched,
            method="估值盘口为当时取得的整点前中间价。收盘替换只检验价格归因敏感度，未改变实际模拟成交、费用和原账本净收益。",
        ),
    )
    print(len(prices), len(pnl), sum(r[-1] for r in prices), sum(r[-1] for r in pnl), matched)
    print(signs[-1])


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("record", "test")
    (record if mode == "record" else main)(int(sys.argv[2]))
