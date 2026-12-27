import time
from pathlib import Path
from sim.book_receipt import validate
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.synchronized import wait_for
from microstructure.watch import request
from short_plan import TIME, PLAN, SIGNATURE, FILE, LIVE

KEY = "e38a38480af116ac236ff32127d302ff465cd00a6b82c14ea51f3f1c74b3c04e"
TIMING = "bb35a66da2a74c3e4abd8ceb4dc30dea2236ece2193cecb143e5979358af48ab"
OUTPUT = LIVE / "forward-desk" / "replacement"
QUOTE = OUTPUT / f"book-{TIME}.json"


def capture():
    record = PLAN.parent / "short-ordering.json"
    assert digest(record) == TIMING and digest(PLAN) == SIGNATURE and digest(FILE) == KEY
    assert read(record)["issued_ms"] < TIME * 1000 and read(FILE)["registered"] < TIME * 1000
    folder = LIVE / "forward/events" / str(TIME)
    order = read(folder / "decision.json")
    assert order["issued_ms"] < TIME * 1000 and order["boundary"] == TIME
    symbol = read(PLAN)["other"]
    assert symbol == "SOLUSDT" and not order["targets"]["positions-6h"]["due"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if QUOTE.exists():
        print("已存", digest(QUOTE))
        return
    assert TIME - 240 <= time.time() < TIME + 70
    wait_for(TIME + 20)
    failed = []
    approved = None
    f = folder / "market.json"
    while time.time() < TIME + 70:
        if not f.exists():
            time.sleep(0.25)
            continue
        auction = read(f)["entries"]
        sold = auction["AKEUSDT"]["time"]
        start = time.time_ns() // 1000000
        if start < sold:
            time.sleep(0.25)
            continue
        try:
            monotonic = time.monotonic_ns()
            prices = request("perp", "depth", dict(symbol=symbol, limit=100))
            received = time.time_ns() // 1000000
            sample = dict(
                boundary=TIME,
                symbol=symbol,
                book=prices,
                time=received,
                rules=auction[symbol]["rules"],
                ordered=start,
                measure_ns=time.monotonic_ns() - monotonic,
            )
            validate(sample, TIME, symbol, received)
            if (TIME + 20) * 1000 <= start <= received < (TIME + 70) * 1000 and sold <= int(
                prices["E"]
            ) <= received + 2000:
                approved = sample
                break
            failed.append([start, received, "超出窗口"])
        except Exception as exc:
            failed.append([start, time.time_ns() // 1000000, type(exc).__name__])
        time.sleep(1.0)
    metadata = dict(
        when=TIME,
        protocol=TIMING,
        plan=KEY,
        engine=digest(Path(__file__)),
        source=digest(f) if f.exists() else None,
        book=approved,
        skips=failed,
    )
    frozen(QUOTE, metadata)
    print(digest(QUOTE), len(failed))
    if approved:
        print(sold, approved["ordered"], approved["book"]["E"], approved["time"])
    else:
        print("未取得可供模拟的SOL后续盘口")


if __name__ == "__main__":
    capture()
