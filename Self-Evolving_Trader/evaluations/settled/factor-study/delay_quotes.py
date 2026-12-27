from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from sim.basket import utc
from sim.book_receipt import validate
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.synchronized import wait_for
from sim.execution_lag import extract
from microstructure.watch import request

PATH = Path("evaluations/live/forward")
HOME = PATH.parent / "forward-desk" / "delay"
PLAN = Path("evaluations/settled/factor-study/iteration/minute-fills/delay-validation.json")
METHOD = "228ac8efc77b30e661cf652c85f08fc1b2165909f23a3b90a677fd78dd25e9cd"
TARGET = (1798344000, 1798358400)
FIRST = 1798336800
DELAY = (20, 60, 180)


def confirm():
    assert digest(PLAN) == METHOD and all(
        digest(PLAN.parent / k) == v for k, v in read(PLAN)["sources"].items()
    )


def names(t):
    return ["1000PEPEUSDT", "WLDUSDT"] if t == TARGET[0] else read(PATH / "trial.json")["symbols"]


def download(t, offset, symbol):
    moment = (t + offset) * 1000
    sent = time.time_ns() // 1000000
    clock = time.monotonic_ns()
    if sent < moment or sent >= moment + 20000:
        return dict(status="请求超时", sent=sent)
    try:
        raw = request("perp", "depth", dict(symbol=symbol, limit=100))
        done = time.time_ns() // 1000000
        duration = time.monotonic_ns() - clock
        item = dict(boundary=t, symbol=symbol, sent=sent, elapsed_ns=duration, time=done, book=raw)
        validate(item, t, symbol, done)
        if done < sent or done >= moment + 20000 or not moment <= raw["E"] < moment + 20000:
            return dict(status="深度时间越界", **item)
        return dict(status="可比", **item)
    except Exception as error:
        return dict(status="采集异常", reason=type(error).__name__, sent=sent, time=time.time_ns() // 1000000)


def run(t):
    confirm()
    assert t in TARGET and t - 240 <= time.time() < t + 200
    event = PATH / "events" / str(t)
    plan = read(event / "decision.json")
    assert plan["issued_ms"] < t * 1000 and read(PATH / "witness" / f"{t}.json")["received"] < t * 1000
    directory = HOME / str(t)
    directory.mkdir(exist_ok=True, parents=True)
    market = event / "market.json"
    for offset in DELAY:
        saved = directory / f"{offset}.json"
        if saved.exists():
            continue
        wait_for(t + offset)
        known = market.is_file() and set(read(market)["entries"]) == set(read(PATH / "trial.json")["symbols"])
        if known:
            with ThreadPoolExecutor(max_workers=2) as group:
                jobs = {s: group.submit(download, t, offset, s) for s in names(t)}
                prices = {s: j.result() for s, j in jobs.items()}
        else:
            prices = {s: dict(status="原始盘口未完成") for s in names(t)}
        frozen(
            saved,
            dict(
                plan=METHOD,
                at=t,
                delay=offset,
                script=digest(Path(__file__)),
                main=digest(market) if known else None,
                quotes=prices,
            ),
        )
        print(
            utc(t),
            offset,
            sum(row["status"] == "可比" for row in prices.values()),
            len(prices),
            digest(saved),
            flush=True,
        )


def collect(root, t):
    confirm()
    assert t in (FIRST, *TARGET) and time.time() >= t + 200
    out = HOME / str(t)
    out.mkdir(exist_ok=True, parents=True)
    file = out / "top.json"
    if not file.exists():
        extract(root, t, t + 3600, file, 20)
    print(utc(t), digest(file))


if __name__ == "__main__":
    step, stamp = sys.argv[1:3]
    if step == "observe":
        run(int(stamp))
    elif step == "extract":
        collect(Path(sys.argv[3]), int(stamp))
    else:
        raise ValueError("未知处理方式")
