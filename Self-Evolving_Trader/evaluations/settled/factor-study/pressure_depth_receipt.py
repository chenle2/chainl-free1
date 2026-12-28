from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time
import math
import sys
import httpx
from sim import book_receipt, paper
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from pressure_audit import HOME
from pressure_six_fills import previous, checkpoint
from pressure_six_paper import (
    ROOT as TRIAL,
    PRIMARY,
    history,
    material,
    register,
    NAMES,
    initial,
    SPEC as GROUP,
)
from pressure_engine import allowance

PLAN = HOME / "observed-exit-98.json"
KEY = "f6d366c52f33370a7c72aaba89b886b9f12cab9902c22aaea04874142b6a926e"
SPEC = read(PLAN)["design"]
ROOT = Path("evaluations/live/exit-observations")


def millis():
    return time.time_ns() // 1000000


def valid(t, minute):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert SPEC["起点"] <= t < SPEC["截止"] and t % 3600 == 0 and minute in SPEC["取样"]
    assert digest(TRIAL / "trial.json") == SPEC["试验"]


def fetch(client, name, t, instant):
    attempts = []
    for i in range(2):
        if millis() >= (instant + 68) * 1000:
            break
        started = millis()
        try:
            response = client.get(
                "https://fapi.binance.com/fapi/v1/depth", params=dict(symbol=name, limit=100)
            )
            done = millis()
            response.raise_for_status()
            book = response.json()
            package = dict(boundary=t, symbol=name, time=done, book=book)
            book_receipt.validate(package, t, name, done)
            if done >= (instant + 90) * 1000:
                raise ValueError("超出采集时间")
            if not 0 <= done - int(book["E"]) <= 30000:
                raise ValueError("盘口数据时间无效")
            if any(len(book[side]) > 100 for side in ("bids", "asks")):
                raise ValueError("超出盘口档位")
            return dict(name=name, opened=started, completed=done, body=package, issues=attempts)
        except (ValueError, KeyError, httpx.HTTPError) as error:
            blocked = isinstance(error, httpx.HTTPStatusError) and error.response.status_code < 500
            attempts.append([started, millis(), type(error).__name__])
            if blocked:
                break
            if i == 0:
                time.sleep(0.5)
    return dict(name=name, opened=None, completed=None, body=None, issues=attempts)


def capture(t, minute):
    valid(t, minute)
    assert minute in (30, 45)
    when = t + minute * 60
    file = ROOT / str(t) / str(minute) / "market.json"
    if not file.exists():
        assert when * 1000 <= millis() < (when + 60) * 1000
        with (
            httpx.Client(
                proxy=os.environ["CHAINL_MARKET_PROXY"],
                trust_env=False,
                timeout=9.0,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
            ) as client,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            rows = list(pool.map(lambda name: fetch(client, name, t, when), NAMES))
        frozen(
            file,
            dict(
                plan=KEY,
                source=digest(Path(__file__)),
                start=t,
                minute=minute,
                confirmed=millis(),
                entries=rows,
            ),
        )
    panel, observations, key = book_at(t, minute)
    print("退出盘口", utc(when), len(panel), len(observations), key)


def book_at(t, minute):
    valid(t, minute)
    group = {}
    facts = []
    if minute == 60:
        file = PRIMARY / "events" / str(t + 3600) / "market.json"
        end = read(file)
        assert end["boundary"] == t + 3600
        for name in NAMES:
            row = end["entries"][name]
            book_receipt.validate(row, t + 3600, name, row["time"])
            book = row["book"]
            group[name] = book
            facts.append([name, row["time"] - (t + 3600) * 1000, -1, row["time"] - int(book["E"]), 0])
        return group, facts, digest(file)
    file = ROOT / str(t) / str(minute) / "market.json"
    snapshot = read(file)
    assert snapshot["plan"] == KEY and snapshot["source"] == digest(Path(__file__))
    assert snapshot["start"] == t and snapshot["minute"] == minute and len(snapshot["entries"]) == 20
    when = t + minute * 60
    for name, r in zip(NAMES, snapshot["entries"], strict=True):
        assert r["name"] == name
        if r["body"] is None:
            facts.append([name, -1, -1, -1, len(r["issues"])])
            continue
        assert when * 1000 <= r["opened"] <= r["completed"] < (when + 90) * 1000
        book_receipt.validate(r["body"], t, name, r["completed"])
        book = r["body"]["book"]
        age = r["completed"] - int(book["E"])
        assert 0 <= age <= 30000
        group[name] = book
        facts.append(
            [name, r["completed"] - when * 1000, r["completed"] - r["opened"], age, len(r["issues"])]
        )
    return group, facts, digest(file)


def expense(book, unit, fraction, tick, volume):
    q = -unit
    mid = 0.5 * (float(book["bids"][0][0]) + float(book["asks"][0][0]))
    amount = abs(q) * mid
    expected = allowance(amount, mid, volume, tick, 2.0, 7.5, 4.0)
    levels = "asks" if q > 0 else "bids"
    top = float(book[levels][0][1]) * fraction
    size = sum(float(k[1]) for k in book[levels]) * fraction
    if size < abs(q) - 1.0e-10:
        return mid, expected, None, 0, size, max(0.0, abs(q) - top)
    if not q:
        return mid, 0.0, 0.0, 0, size, 0.0
    pending = abs(q)
    used = 0
    value = 0.0
    for price, qty in book[levels]:
        fill = min(pending, fraction * float(qty))
        used += 1
        value += fill * float(price)
        pending -= fill
        if pending < 1.0e-10:
            break
    assert pending < 1.0e-8
    factor = 2.0 * (1.0 + math.sqrt(amount / max(1.0, 0.001 * volume)))
    raw = math.copysign(value, q)
    effective = raw + value * factor * 1.0e-4
    spread = 0.0002 * mid
    floor = (q * mid + abs(q) * spread) * (1.0 + math.copysign(factor / 10000.0, q))
    traded = max(effective, floor)
    if fraction == 1.0:
        price = paper.executable(book, q, dict(slippage=factor, commission=7.5, spread=4.0))
        assert abs(traded - price * q) < 1.0e-6
    observed = traded - q * mid + abs(traded) * 0.00075
    return mid, expected, observed, used, size, max(0.0, abs(q) - top)


def valuation(t, group):
    trial = register(False)
    database, _ = previous(t, trial)
    shots, anchor = checkpoint(t, trial, False)
    feed = material(t)
    close = history(t)[-1, :, 3]
    account = []
    entries = []
    for portion in SPEC["份额"]:
        for code, _, _, _, _ in GROUP["模型"]:
            for invest in (0, 1):
                book = database.get((code, 0, invest), initial())
                holdings = [s for s in shots if s["code"] == code and s["reinvest"] == invest]
                assert [h["symbol"] for h in holdings] == list(NAMES)
                cap = [code, invest, portion]
                raw = 0.0
                expected = 0.0
                paid = 0.0
                unpriced = 0
                misses = 0
                size = 0.0
                needed = 0.0
                levels = 0
                excess = 0
                for j, v in enumerate(holdings):
                    name = v["symbol"]
                    action = v["observation"]
                    qty = action["期末仓位"]
                    if not qty and not action["成交量"] and not book.held[j]:
                        continue
                    if name not in group:
                        if qty:
                            unpriced += 1
                        if qty:
                            entries.append(
                                [
                                    *cap,
                                    name,
                                    qty,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    "缺少盘口",
                                ]
                            )
                            continue
                        mid = 0.0
                        planned = cost = count = depth = extra = 0.0
                    else:
                        mid, planned, cost, count, depth, extra = expense(
                            group[name], qty, portion, feed["tick"][j], feed["volume"][j]
                        )
                    level = qty * mid
                    move = (
                        level
                        - book.held[j] * close[j]
                        - action["成交量"] * action["成交参考价"]
                        + action["手续费"]
                        + action["资金费"]
                        + book.reserve[j]
                    )
                    raw += move
                    expected += planned
                    size += abs(level)
                    levels = max(levels, count)
                    excess += int(extra > 1.0e-8)
                    if cost is None:
                        misses += 1
                        needed += mid * max(0.0, abs(qty) - depth)
                    else:
                        paid += cost
                    entries.append(
                        [
                            *cap,
                            name,
                            qty,
                            mid,
                            level,
                            move,
                            planned,
                            cost,
                            count,
                            depth,
                            extra,
                            mid * max(0.0, abs(qty) - depth),
                            "可估算" if cost is not None else "数量不足",
                        ]
                    )
                available = not (unpriced or misses)
                cost_diff = paid - expected if available else None
                current = book.cash + raw
                account.append(
                    [
                        *cap,
                        book.cash,
                        size,
                        unpriced,
                        misses,
                        needed,
                        levels,
                        excess,
                        expected if not unpriced else None,
                        paid if available else None,
                        cost_diff,
                        current - expected if not unpriced else None,
                        current - paid if available else None,
                    ]
                )
    assert len(account) == 20
    return account, entries, anchor


def evaluate(t, minute):
    books, times, key = book_at(t, minute)
    accounts, detail, receipt = valuation(t, books)
    where = ROOT / str(t) / str(minute)
    where.mkdir(parents=True, exist_ok=True)
    results = {}
    for tag, cols, rows in [
        ("latency", "合约 观测偏移毫秒 请求耗时毫秒 行情时间差毫秒 异常数", times),
        (
            "valuation",
            "模型 复投 份额 起始权益 持仓总额 缺价 缺量 缺量名义 所需档数 超首档数 原预计费用 可见退出费用 额外费用 预计净值 可见退出净值",
            accounts,
        ),
        (
            "contracts",
            "模型 复投 份额 合约 期末数量 中间价 期末名义 毛变化 原预计费用 可见退出费用 所需档数 可见深度 首档缺量 缺量名义 结果",
            detail,
        ),
    ]:
        f = where / (tag + ".csv")
        assert all(len(r) == len(cols.split()) for r in rows), tag
        write_csv(f, cols.split(), rows)
        results[f.name] = digest(f)
    out = where / "proof.json"
    frozen(
        out,
        dict(source=digest(Path(__file__)), stamp=t, minute=minute, book=key, orders=receipt, files=results),
    )
    print(utc(t), minute, len(books), "核验", digest(out))
    print(
        "52号两档可见量",
        [
            [round(q, 5) if isinstance(q, float) else q for q in r]
            for r in accounts
            if r[0] == 52 and not r[1]
        ],
    )
    valid = sorted(r[2] for r in times if r[2] >= 0)
    print("正常、最快、中位、最慢", len(valid), [valid[i] for i in (0, len(valid) // 2, -1)] if valid else [])


def test(t):
    valid(t, 30)
    live = read(PRIMARY / "events" / str(t) / "market.json")
    at = {name: q["book"] for name, q in live["entries"].items()}
    summary, quotes, anchor = valuation(t, at)
    print(len(summary), len(quotes), anchor)
    print([v for v in summary if v[0] == 52 and v[1] == 0])


if __name__ == "__main__":
    name, t, minute = sys.argv[1:]
    if name == "capture":
        capture(int(t), int(minute))
    elif name == "evaluate":
        evaluate(int(t), int(minute))
    else:
        raise ValueError(name)
