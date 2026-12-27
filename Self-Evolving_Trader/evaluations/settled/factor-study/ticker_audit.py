from pathlib import Path
import sys
import math
from contextlib import closing
from statistics import median
from sim.basket import utc, readonly
from sim.group_ledger import read, frozen, verify
from sim.regime_observation import digest
from sim.live_table import write
from sim.book_receipt import validate
from capital_control import TRIAL, BOOK

ROOT = BOOK.parent / "forward-desk" / "observations"


def extract(source, stop):
    meta = read(BOOK / "trial.json")
    assert digest(BOOK / "trial.json") == TRIAL and meta["start"] < stop <= meta["end"] and stop % 3600 == 0
    watch = set(meta["symbols"])
    dest = ROOT / str(stop)
    dest.mkdir(exist_ok=True, parents=True)
    capture = dest / "chronology.json"
    if capture.exists():
        assert read(capture)["stop"] == stop
        print(digest(capture))
        return
    events = {}
    with closing(readonly(source / "quotes.sqlite3")) as db:
        data = db.execute(
            "select ts,symbol,price,bid,ask,bid_qty,ask_qty,book_ms from quotes where ts>=? and ts<? order by ts,symbol",
            ((meta["start"] - 120) * 1000, stop * 1000),
        )
        entries = {}
        for stamp, coin, *numbers in data:
            record = entries.setdefault(stamp, {})
            if coin in watch:
                assert coin not in record
                record[coin] = numbers
    frames = []
    for stamp, rows in entries.items():
        tick = [v[-1] for v in rows.values() if v[-1] is not None]
        assert tick
        frames.append([stamp, len(rows), min(tick), max(tick), sum(v[1] >= v[2] for v in rows.values())])
    for t in range(meta["start"], stop + 1, 3600):
        key = max(ts for ts in entries if ts < t * 1000)
        events[str(t)] = dict(time=key, quotes=entries[key])
    frozen(
        capture,
        dict(
            start=meta["start"],
            stop=stop,
            trial=TRIAL,
            source=digest(Path(__file__)),
            frames=frames,
            marks=events,
        ),
    )
    print(utc(stop), len(frames), len(events), digest(capture))


def examine(stop):
    folder = ROOT / str(stop)
    path = folder / "chronology.json"
    stored = read(path)
    trial = read(BOOK / "trial.json")
    assert (
        stored["source"] == digest(Path(__file__)) and stored["trial"] == digest(BOOK / "trial.json") == TRIAL
    )
    assert verify(BOOK)["through"] >= stop == stored["stop"]
    start = trial["start"]
    steps = stored["frames"]
    assert all(a[0] < b[0] for a, b in zip(steps, steps[1:]))
    missing = []
    lag = []
    for a, b in zip(steps, steps[1:]):
        d = b[0] - a[0]
        lag.append(d)
        if d > 45000:
            boundaries = [t for t in range(start, stop + 1, 3600) if a[0] + 45000 < t * 1000 <= b[0]]
            missing.append([a[0], b[0], d, len(boundaries)])
    rows = []
    sources = {}
    for ts, prior in stored["marks"].items():
        now = int(ts)
        utc_before = prior["time"]
        source = BOOK / "events" / ts / "market.json"
        data = read(source)
        sources[ts] = digest(source)
        assert 0 < now * 1000 - utc_before <= 45000 and now * 1000 > prior["time"]
        assert data["quotes"] == prior["quotes"]
        blank = now == trial["end"]
        assert bool(data["entries"]) != blank
        signal = read(BOOK / "events" / ts / "decision.json") if not blank else None
        if signal:
            assert signal["issued_ms"] < now * 1000
            assert read(BOOK / "witness" / (ts + ".json"))["received"] < now * 1000
        for coin in trial["symbols"]:
            q = prior["quotes"][coin]
            assert 0 < q[1] <= q[2] and 0 < now * 1000 - q[-1] <= 240000
            depth = data["before"][coin]
            validate(
                dict(boundary=now, time=depth["received"], symbol=coin, book=depth),
                now,
                coin,
                depth["received"],
            )
            assert 0 < now * 1000 - depth["received"] <= 30000
            item = data["entries"].get(coin)
            if item:
                validate(item, now, coin, item["time"])
                assert (
                    now * 1000 <= item["book"]["E"]
                    and (now + trial["delay"]) * 1000 <= item["time"] < (now + trial["timeout"]) * 1000
                )
            rows.append(
                [
                    utc(now),
                    coin,
                    utc_before,
                    q[-1],
                    now * 1000 - utc_before,
                    now * 1000 - q[-1],
                    depth["received"],
                    depth["E"],
                    signal["issued_ms"] if signal else None,
                    item["time"] if item else None,
                    item["book"]["E"] if item else None,
                    item["time"] - (now + trial["delay"]) * 1000 if item else None,
                ]
            )
    assert len(rows) == 20 * ((stop - start) // 3600 + 1)
    trades = 0
    for uid in trial["versions"]:
        for order in read(BOOK / uid / "paper.json")["trades"]:
            if not start * 1000 <= order["ts"] < stop * 1000:
                continue
            t = order["ts"] // 3600000 * 3600
            entry = read(BOOK / "events" / str(t) / "market.json")["entries"][order["symbol"]]
            assert order["ts"] == entry["time"]
            trades += 1
    files = {}
    for f, heading, records in [
        ("gaps", "起始毫秒 恢复毫秒 间隔毫秒 受影响整点", missing),
        (
            "timeline",
            "整点UTC 合约 行情入库毫秒 一档事件毫秒 行情距整点毫秒 一档距整点毫秒 平仓盘口收到毫秒 平仓盘口事件毫秒 决策毫秒 成交接收毫秒 成交事件毫秒 扣预设等待后的毫秒",
            rows,
        ),
    ]:
        out = folder / (f + ".csv")
        write(out, heading.split(), records)
        files[out.name] = digest(out)
    stats = dict(
        samples=len(steps),
        missing=sum(1 for r in steps if r[1] != 20),
        median_ms=median(lag),
        max_ms=max(lag),
        long=len(missing),
        boundaries=sum(g[-1] for g in missing),
        max_before_ms=max(r[4] for r in rows),
        oldest_exchange_ms=max(r[5] for r in rows),
        through=stop,
        trades=trades,
    )
    assert all(math.isfinite(v) for v in stats.values())
    frozen(folder / "timing.json", dict(source=digest(path), ledger=sources, files=files, totals=stats))
    print(stats)


if __name__ == "__main__":
    mode, t = sys.argv[1:3]
    if mode == "read":
        extract(Path(sys.argv[3]), int(t))
    elif mode == "check":
        examine(int(t))
    else:
        raise ValueError("未知步骤")
