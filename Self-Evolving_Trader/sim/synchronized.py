from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import logging
from pathlib import Path
import time

from microstructure.funding import read_rates
from microstructure.watch import request
from . import book_receipt, paper
from .basket import load_panel, timestamp, utc
from .group_ledger import cohorts, commit, frozen, initialize, read
from .net_rate import from_frame
from .rate_live import decide


def targets(source, manifest, models, boundary):
    start = timestamp(manifest["asof"]) - 40 * 86400
    end = boundary - 3600
    names = manifest["symbols"]
    frame = load_panel(source, "1h", start, end, universe=names)
    rules = read(source / "quotes.json")["rules"]
    view = from_frame(frame, rules)
    history = {}
    result = {}
    for name, model in models.items():
        reference = None
        if "market_cycle" in model:
            cycle = model["market_cycle"]
            key = cycle["symbol"], cycle["days"] * 86400
            if key not in history:
                past = load_panel(
                    source, "1h", start - key[1], end - key[1], universe=[key[0]], required_funding=False
                )
                history[key] = past.close[:, 0]
            reference = history[key]
        result[name] = decide(view, model, manifest["start"], boundary, reference)
    return result


def prepare(source, manifest, models, boundary):
    if time.time() >= boundary:
        raise ValueError("不能补作过期的决策")
    plans = targets(source, manifest, models, boundary)
    due = paper.expected_payments(boundary, manifest["symbols"])
    issued = time.time_ns() // 1000000
    if issued >= boundary * 1000:
        raise ValueError("本次决策超过截止时间")
    return dict(boundary=boundary, issued_ms=issued, input_end=boundary - 3600, due=due, targets=plans)


def order_books(names, first_ms, last_ms, rules, captured):
    def download(name):
        book = request("perp", "depth", dict(symbol=name, limit=100))
        received = time.time_ns() // 1000000
        if not first_ms <= received < last_ms or not first_ms <= int(book["E"]) < last_ms:
            raise ValueError(f"{name} 报价未落在约定的成交窗口内")
        sample = dict(book=book, time=received, rules=rules[name], symbol=name, boundary=first_ms // 1000)
        book_receipt.validate(sample, sample["boundary"], name, received)
        return sample

    with ThreadPoolExecutor(max_workers=3) as pool:
        requests = {name: pool.submit(download, name) for name in names if name not in captured}
        for name, response in requests.items():
            try:
                captured[name] = response.result()
            except Exception:
                logging.exception("未取得 %s 的当前盘口", name)
    if set(names).difference(captured):
        raise ValueError("共同盘口不完整")
    return {k: captured[k] for k in names}


def marks(source, names, boundary, captured):
    initial = paper.closing_books(source, boundary)
    known = {k: v for k, v in initial.items() if k in names}
    missing = set(names).difference(known)
    if missing:
        rules = read(source / "quotes.json")["rules"]
        substitutes = order_books(sorted(missing), (boundary - 30) * 1000, boundary * 1000, rules, captured)
        known.update({k: dict(x["book"], received=x["time"]) for k, x in substitutes.items()})
    return known


def snapshot(source, manifest, boundary, before, captured):
    names = manifest["symbols"]
    quotes = paper.last_quotes(source, boundary)
    missing = set(names).difference(quotes)
    if missing:
        raise ValueError("整点前缺少有效报价 " + str(sorted(missing)))
    entries = {}
    if boundary != manifest["end"]:
        rules = read(source / "quotes.json")["rules"]
        entries = order_books(
            names, boundary * 1000, (boundary + manifest["timeout"]) * 1000, rules, captured
        )
        for key, item in entries.items():
            item["boundary"] = boundary
            book_receipt.validate(item, boundary, key, item["time"])
    return dict(boundary=boundary, quotes={k: list(quotes[k]) for k in names}, before=before, entries=entries)


def funding(source, names, boundary, due):
    end = boundary + 60
    rows = [r for r in paper.funding_rates(source, boundary, end) if r[0] in names]
    if set(due).difference(r[0] for r in rows):
        raw = request(
            "perp", "fundingRate", dict(startTime=boundary * 1000, endTime=end * 1000 - 1, limit=1000)
        )
        rows = read_rates(raw, set(names), boundary * 1000, end * 1000)
    missing = set(due).difference(r[0] for r in rows)
    if missing:
        raise ValueError("尚未公布资金费 " + str(sorted(missing)))
    return dict(boundary=boundary, rows=[list(row) for row in rows])


def wait_for(stamp):
    while (left := stamp - time.time()) > 0:
        time.sleep(min(30.0, left))


def collect(path, ready, deadline, operation):
    if path.exists():
        return read(path)
    wait_for(ready)
    while time.time() < deadline:
        try:
            data = operation()
        except Exception:
            logging.exception("共同观测未完成 %s", path.name)
            time.sleep(2.0)
            continue
        frozen(path, data)
        return data
    raise RuntimeError(f"观测时间已过，保留缺口 {path}")


def observe(source, output, models, manifest, at):
    folder = output / "events" / str(at)
    before_cache, entry_cache = {}, {}
    terminal = at == manifest["end"]
    decision = payment = None
    if not terminal:
        decision = collect(
            folder / "decision.json", at - manifest["lead"], at, lambda: prepare(source, manifest, models, at)
        )
        print("decision", utc(at), len(decision["targets"]), utc(decision["issued_ms"] // 1000), flush=True)
    before = collect(
        folder / "before.json", at - 7, at + 5, lambda: marks(source, manifest["symbols"], at, before_cache)
    )
    delay = 0 if terminal else manifest["delay"]
    event = collect(
        folder / "market.json",
        at + delay,
        at + manifest["timeout"],
        lambda: snapshot(source, manifest, at, before, entry_cache),
    )
    if not terminal:
        print("books", utc(at), len(event["entries"]), flush=True)
        payment = collect(
            folder / "funding.json",
            at + 100,
            at + 600,
            lambda: funding(source, manifest["symbols"], at, decision["due"]),
        )
    status = commit(output, manifest, models, decision, event, payment)
    print("confirmed", utc(at), status["hours"], len(status["rows"]), flush=True)


def run(source, output, manifest, models):
    last = (
        read(output / "status.json")["through"]
        if (output / "status.json").is_file()
        else manifest["start"] - 3600
    )
    if last > manifest["end"] or last < manifest["start"] - 3600 or last % 3600:
        raise ValueError("进度文件的时间无效")
    for at in range(last + 3600, manifest["end"] + 1, 3600):
        observe(source, output, models, manifest, at)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--groups", nargs="+", required=True)
    cli.add_argument("--start", type=timestamp, required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--delay", type=int, default=5)
    cli.add_argument("--lead", type=int, default=480)
    cli.add_argument("--timeout", type=int, default=90)
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    if not 0 <= args.delay < args.timeout <= 120 or not 30 <= args.lead < 3600:
        cli.error("决策和执行时间无效")
    if args.output.resolve() in (args.source.resolve(), args.models.resolve()):
        cli.error("比较账本必须与行情及模型源分开")
    models, identity = cohorts(args.models, args.groups, args.start, args.end)
    manifest = dict(identity, delay=args.delay, lead=args.lead, timeout=args.timeout)
    if args.probe:
        event = prepare(args.source, manifest, models, args.start)
        print(
            len(event["targets"]), utc(event["input_end"]), sum(d["due"] for d in event["targets"].values())
        )
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initialize(args.output, args.models, manifest)
        run(args.source, args.output, manifest, models)


if __name__ == "__main__":
    main()
