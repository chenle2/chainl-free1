from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import math
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import readonly, utc
from .group_ledger import frozen, read
from .live_table import write
from .loss_diagnostics import series
from .paper import executable

DELAYS = (0, 5, 60, 180)
HOUR = 3600


def extract(root, first, end, dest, window):
    if first % HOUR or end % HOUR or end <= first or window < 1 or window >= 55:
        raise ValueError("报价记录窗口不正确")
    records = {}
    with closing(readonly(root / "quotes.sqlite3")) as db:
        for at in range(first, end, HOUR):
            items = defaultdict(list)
            for offset in DELAYS:
                start = (at + offset) * 1000
                observed = set()
                query = db.execute(
                    "SELECT ts,symbol,bid,ask,bid_qty,ask_qty,book_ms FROM quotes "
                    "WHERE ts>=? AND ts<=? ORDER BY ts,symbol",
                    (start, start + window * 1000),
                )
                for row in query:
                    ts, symbol, *quote = row
                    if symbol in observed:
                        continue
                    observed.add(symbol)
                    items[offset].append([ts, symbol, *quote])
            records[str(at)] = {str(k): v for k, v in items.items()}
    data = dict(first=first, end=end, window=window, records=records)
    frozen(dest, data)
    print(utc(first), utc(end), len(records), sum(len(v) for g in records.values() for v in g.values()))


def matched_quote(record, amount, cost, stamp, deadline, max_age):
    if not record:
        return dict(status="缺少采样")
    ts, name, bid, ask, bid_qty, ask_qty, book_ms = record
    if not stamp <= ts <= deadline or not 0 < bid < ask or not math.isfinite(bid + ask):
        return dict(status="报价无效")
    if book_ms is None or book_ms < stamp or ts - book_ms > max_age or ts - book_ms < -2000:
        return dict(status="时点或时效不符")
    if min(bid_qty, ask_qty) < 0 or not math.isfinite(bid_qty + ask_qty):
        return dict(status="数量无效")
    if abs(amount) > (ask_qty if amount > 0 else bid_qty) + 1.0e-10:
        return dict(status="一档数量不足")
    book = {"bids": [[bid, bid_qty]], "asks": [[ask, ask_qty]]}
    price = executable(book, amount, cost)
    debit = price * amount + price * abs(amount) * cost["commission"] / 10000.0
    return dict(
        status="可比",
        price=price,
        debit=debit,
        received=ts,
        age=(ts - book_ms) * 0.001,
        lag=(ts - stamp) * 0.001,
    )


def quote_matrix(snapshot):
    lookup = {}
    for stamp, parts in snapshot["records"].items():
        for lag, orders in parts.items():
            for row in orders:
                key = (int(stamp), int(lag), row[1])
                if key in lookup:
                    raise ValueError("同一固定时点重复采样")
                lookup[key] = row
    return lookup


def assess(quote, window, deal, at, allocation, terms, max_age):
    receipts = {}
    symbol = deal["symbol"]
    units = deal["quantity"]
    for lag in DELAYS:
        stamp = (at + lag) * 1000
        data = quote.get((at, lag, symbol))
        cost = terms
        if allocation.get("rate") and data:
            mid = (data[2] + data[3]) * 0.5
            participation = abs(units) * mid / max(1.0, allocation["volume"][symbol] * 0.001)
            cost = dict(terms, slippage=terms["slippage"] * (1.0 + math.sqrt(participation)))
        matched = matched_quote(data, units, cost, stamp, stamp + window * 1000, max_age)
        if matched["status"] == "可比":
            matched["edge"] = deal["price"] * units + deal["fee"] - matched["debit"]
        receipts[lag] = matched
    return receipts


def identify(records, start, end):
    return [t for t in records if start * 1000 <= t["ts"] < end * 1000 and not t.get("passive")]


def compare(live, root, aligned, file, output, max_age):
    sample = read(file)
    diag = read(live / "diagnosis/index.json")
    end = diag["through"]
    if sample["end"] != end:
        raise ValueError("延迟复核覆盖范围有误")
    quote = quote_matrix(sample)
    rows = []
    totals = []
    histogram = Counter()
    latency = []
    all_terms = defaultdict(list)
    unique = set()
    accounts = {}
    for batch, path in series(live, root, aligned):
        uid = batch + "." + path.name
        state = read(path / "paper.json")
        report = read(live / "diagnosis" / (uid + ".json"))
        if (
            report["through"] != end
            or report["summary"]["model"] != state["model"]
            or sample["first"] > state["first"]
        ):
            raise ValueError("账户与复核记录时点不同")
        terms = state["scenario"]["costs"]
        decisions = {v["boundary"]: v for v in state["forecasts"]}
        checks = []
        for row in report["rows"]:
            left, right = row["start"], row["end"]
            trades = identify(state["trades"], left, right)
            valid = []
            expected = []
            for item in trades:
                at = item["ts"] // 3600000 * HOUR
                allocation = decisions[at].get("allocation") or {}
                quotes = assess(quote, sample["window"], item, at, allocation, terms, max_age)
                elapsed = item["ts"] * 0.001 - at
                scheduled = row["configured_delay"]
                extra = elapsed - scheduled
                latency.append(extra)
                comparable = all(x["status"] == "可比" for x in quotes.values())
                if comparable:
                    valid.append(quotes)
                    unique.add((at, item["symbol"], int(item["quantity"] > 0)))
                for k, data in quotes.items():
                    histogram[k, data["status"]] += 1
                    rows.append(
                        [
                            uid,
                            utc(at),
                            item["symbol"],
                            item["quantity"],
                            item["price"],
                            item["fee"],
                            scheduled,
                            elapsed,
                            extra,
                            k,
                            data["status"],
                            data.get("lag"),
                            data.get("age"),
                            data.get("price"),
                            data.get("edge"),
                            "是" if comparable else "否",
                        ]
                    )
                if comparable:
                    for k, value in quotes.items():
                        all_terms[k].append(value["edge"])
                planned = quotes.get(scheduled)
                if planned and planned["status"] == "可比":
                    expected.append(planned["edge"])
            sensitivity = {str(k): math.fsum(x[k]["edge"] for x in valid) if valid else None for k in DELAYS}
            complete = bool(trades) and len(valid) == len(trades)
            aligned_diff = math.fsum(expected) if len(expected) == len(trades) and trades else None
            detail = dict(
                start=left,
                end=right,
                trades=len(trades),
                matched=len(valid),
                estimated=sensitivity,
                complete=complete,
                planned_difference=aligned_diff,
            )
            checks.append(detail)
            totals.append(
                [
                    uid,
                    utc(left),
                    utc(right),
                    row["net"],
                    len(trades),
                    len(valid),
                    int(complete),
                    *sensitivity.values(),
                    aligned_diff,
                ]
            )
        accounts[uid] = checks
    summary = dict(
        through=end,
        start=sample["first"],
        window=sample["window"],
        age=max_age * 0.001,
        trades=len(latency),
        matched=len(all_terms[0]),
        distinct=len(unique),
        delay=np.percentile(latency, [50, 90, 99]).tolist() if latency else [],
        tests=[
            dict(
                seconds=k,
                status={cause: n for (time, cause), n in histogram.items() if time == k},
                mean=math.fsum(all_terms[k]) / len(all_terms[k]) if all_terms[k] else None,
            )
            for k in DELAYS
        ],
    )
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "summary.json", summary)
    for uid, checks in accounts.items():
        atomic_json(output / (uid + ".json"), dict(account=uid, through=end, checks=checks))
    write(
        output / "time-shifts.csv",
        [
            "账户",
            "开始 UTC",
            "结束 UTC",
            "实际净收益",
            "主动交易数",
            "四档均可比笔数",
            "全部可比",
            "0秒相对实际",
            "5秒相对实际",
            "60秒相对实际",
            "180秒相对实际",
            "预设时点相对实际",
        ],
        totals,
    )
    write(
        output / "arrival.csv",
        [
            "账户",
            "决策 UTC",
            "合约",
            "数量",
            "实际价格",
            "实际手续费",
            "原定等待秒",
            "实际偏移秒",
            "超出预设秒",
            "对照延时秒",
            "可比性",
            "延迟后等待报价秒",
            "盘口年龄秒",
            "对照价格",
            "对照相对实际",
            "四档均可比",
        ],
        rows,
    )
    print(utc(end), len(accounts), len(latency), summary["matched"], summary["distinct"], summary["delay"])
    print([(r["seconds"], r["mean"]) for r in summary["tests"]])
    return summary


def main():
    cli = argparse.ArgumentParser()
    task = cli.add_subparsers(dest="action", required=True)
    collect = task.add_parser("extract")
    for key in ("first", "end", "window"):
        collect.add_argument("--" + key, required=True, type=int)
    score = task.add_parser("compare")
    for key in ("live", "aligned", "file"):
        score.add_argument("--" + key, type=Path, required=True)
    score.add_argument("--age", required=True, type=int)
    for item in (collect, score):
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--original", type=Path, required=True)
    a = cli.parse_args()
    if a.action == "extract":
        extract(a.original, a.first, a.end, a.output, a.window)
    else:
        compare(a.live, a.original, a.aligned, a.file, a.output, a.age)


if __name__ == "__main__":
    main()
