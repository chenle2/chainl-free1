from __future__ import annotations
import sys
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.synchronized import wait_for
from sim import book_receipt
from pilot_prompt_policy import screen, decision
from pilot_signal_freeze import review, ROOT
from pilot_public_book import client, depth, stamp
from pressure_forward_market import frame
from pressure_mark_restore import validate
from pressure_restart_bars import ROOT as EVENTS
from pressure_audit import HOME
from live_inputs import request

PLAN = HOME / "prompt-orders-124.json"
KEY = "67d4c3bd4d331989f7307c170933485c66d7ccc016ad5d2ac1c2e8919fe8f9d6"
SPEC = read(PLAN)["design"]
DEST = Path("evaluations/live/prompt-orders")
PUBLIC = Path("evaluations/live/prompt-board")


def validate_files(t):
    at = t + 900
    assert at in SPEC["时刻"] and digest(PLAN) == KEY
    assert all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    intent, receipt = review(t, False)
    account = ROOT / "account" / f"{t}.json"
    latest = read(account)
    assert latest["through"] == t and latest["paper"] is True and intent["action"] == at
    before = latest["accounts"][0]
    published = read(ROOT.parent / "pilot-board" / f"{t}.json")
    assert hashlib.sha256(published["data"].encode()).hexdigest() == published["checksum"]
    assert json.loads(published["data"])["proof"] == digest(account)
    assert not before["name"] and before["original"] == 80.0 and len(before["positions"]) <= 2
    assert (
        abs(
            before["cash"]
            - (
                80.0
                + sum(e["realized"] - e["fee"] for e in before["actions"])
                - sum(e["paid"] for e in before["payments"])
            )
        )
        < 1.0e-7
    )
    f = EVENTS / "events" / str(t) / "funding.json"
    rates = read(f)
    assert rates["boundary"] == t
    policy = Path(__file__).with_name("pilot_prompt_policy.py")
    context = dict(
        plan=KEY,
        previous=digest(account),
        input=receipt,
        dues=digest(f),
        source=digest(Path(__file__)),
        policy=digest(policy),
    )
    names = screen(intent, before)[0]
    return at, names, intent, before, rates["rows"], context


def read_kline(io, at, arg):
    name, market = arg
    q = dict(interval="1m", symbol=name, startTime=(at - 900) * 1000, endTime=at * 1000 - 1, limit=15)
    url = "/fapi/v1/" + ("markPriceKlines" if market == "mark" else "klines")
    last = ""
    for _ in range(2):
        opened = stamp()
        try:
            v = request(io, url, q)
            received = stamp()
            (frame if market == "perp" else validate)(v, at - 900, at)
            return dict(symbol=name, market=market, opened=opened, received=received, rows=v)
        except (ValueError, AssertionError) as err:
            last = type(err).__name__
            time.sleep(0.35)
    raise ValueError(f"{name}分钟数据不完整 {last}")


def tables(raw, names, at):
    parsed = {s: {} for s in names}
    for row in raw:
        sym = row["symbol"]
        key = row["market"]
        assert key in ("perp", "mark") and key not in parsed[sym]
        assert at * 1000 <= row["opened"] <= row["received"] < (at + 60) * 1000
        values = row["rows"]
        parsed[sym][key] = (
            frame(values, at - 900, at) if key == "perp" else validate(values, at - 900, at)[:, 1:]
        )
    assert all(set(rows) == {"perp", "mark"} for rows in parsed.values())
    return parsed


def quotes(raw, at, names, latest, check):
    assert sorted(x["symbol"] for x in raw) == names
    books = {}
    for row in raw:
        assert row["venue"] == "perp" and latest <= row["opened"] <= row["received"] <= check
        if not row["timely"]:
            continue
        event = int(row["event"])
        key = row["symbol"]
        assert event == int(row["book"]["E"])
        if event < at * 1000 or check - event > SPEC["行情时效"] or event > check + 250:
            continue
        if check - row["opened"] > SPEC["行情时效"]:
            continue
        book_receipt.validate(
            dict(boundary=at, symbol=key, book=row["book"], time=row["received"]), at, key, row["received"]
        )
        books[key] = row
    return books


def derive(bundle, packet):
    at, names, plan, account, payments, context = bundle
    assert packet["context"] == context and packet["action"] == at and packet["started"] < at * 1000
    before = packet["minute"]
    bars = tables(before, names, at)
    cutoff = max((r["received"] for r in before), default=at * 1000)
    checked = packet["verified"]
    assert cutoff <= checked < (at + SPEC["时限秒"]) * 1000
    books = quotes(packet["quotes"], at, names, cutoff, checked)
    result = decision(plan, account, bars, payments, books)
    unavailable = sorted(set(names) - set(books))
    for s in unavailable:
        assert not any(
            z["symbol"] == s
            for bucket in ("fresh", "profiles")
            for plan in result[bucket]
            for z in plan["orders"]
        )
    age = max((checked - int(x["event"]) for x in books.values()), default=0)
    return dict(
        result=result,
        unavailable=unavailable,
        oldest=age,
        minutes=cutoff,
        events={k: [v["opened"], v["event"], v["received"]] for k, v in books.items()},
    )


def compact(packet, output, when, checksum):
    at = packet["action"]
    body = dict(
        paper=True,
        action=at,
        created=when,
        verified=packet["verified"],
        before=packet["started"],
        until=at + 60,
        previous=packet["context"]["previous"],
        source=checksum,
        **output,
    )
    assert (
        packet["verified"] <= when < (at + 60) * 1000
        and when - packet["verified"] + output["oldest"] <= SPEC["行情时效"]
    )
    for opening, event, received in output["events"].values():
        assert when - opening <= SPEC["行情时效"] and received <= when and when - event <= SPEC["行情时效"]
    payload = json.dumps(body, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return dict(data=payload, checksum=hashlib.sha256(payload.encode()).hexdigest())


def sample(t):
    bundle = validate_files(t)
    at, names, _, _, _, context = bundle
    started = stamp()
    folder = DEST / str(at)
    file = folder / "quote.json"
    assert started < at * 1000 and not file.exists()
    frozen(folder / "ready.json", dict(when=started, context=context, action=at, names=names))
    print("事前资料", at, names, started, flush=True)
    wait_for(at + 0.25)
    with client() as io, ThreadPoolExecutor(max_workers=4) as pool:
        items = [(name, venue) for name in names for venue in ["perp", "mark"]]
        records = list(pool.map(lambda args: read_kline(io, at, args), items))
        tables(records, names, at)
        tape = list(pool.map(lambda name: depth(io, ("perp", name, at)), names))
        packet = dict(
            context=context, action=at, started=started, minute=records, quotes=tape, verified=stamp()
        )
        frozen(file, packet)
        result = derive(bundle, packet)
        source = digest(file)
        when = stamp()
        published = compact(packet, result, when, source)
        frozen(PUBLIC / f"{at}.json", published)
        visible = stamp()
        frozen(
            folder / "receipt.json", dict(published=visible, file=digest(PUBLIC / f"{at}.json"), raw=source)
        )
        print(
            "意向发布时间", at, "耗时毫秒", visible - at * 1000, "缺报价", result["unavailable"], flush=True
        )


def audit(t):
    bundle = validate_files(t)
    at, names, _, _, _, context = bundle
    folder = DEST / str(at)
    book = folder / "quote.json"
    packet = read(book)
    ready = read(folder / "ready.json")
    assert ready == dict(when=packet["started"], context=context, action=at, names=names)
    output = derive(bundle, packet)
    file = PUBLIC / f"{at}.json"
    published = read(file)
    now = json.loads(published["data"])["created"]
    assert published == compact(packet, output, now, digest(book))
    proof = read(folder / "receipt.json")
    assert proof["published"] >= now and proof["file"] == digest(file) and proof["raw"] == digest(book)
    result = output["result"]
    print(
        "执行时点",
        at,
        proof["published"] - at * 1000,
        "毫秒",
        "最旧盘口",
        output["oldest"],
        "未核对报价",
        output["unavailable"],
    )
    print("当前状态", result["current"])
    print(
        "从现金开始",
        [
            (v["scale"], v["nominal"], v["remaining"], [(p["symbol"], p["qty"]) for p in v["orders"]])
            for v in result["fresh"]
        ],
    )


if __name__ == "__main__":
    action = sys.argv[1]
    when = int(sys.argv[2])
    if action == "sample":
        sample(when)
    elif action != "audit":
        raise ValueError("不支持的操作")
    audit(when)
