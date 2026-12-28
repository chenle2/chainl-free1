from __future__ import annotations
import time
import os
from pathlib import Path
import httpx
from pressure_audit import HOME, tab
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from live_inputs import request

DEST = HOME / "during-gap-123"
PLAN = DEST.with_suffix(".json")
KEY = "f87279a43aa94a9c975743ac323d787c7cb45644d52c30d923bb9749a57fa00e"
SPEC = read(PLAN)["design"]
BEGIN = SPEC["时间"][0] // 3600 * 3600
END = BEGIN + 900


def validate(rows, step):
    seen = set()
    for row in rows:
        t = int(row[0]) // 1000
        assert t not in seen and BEGIN <= t < END and t % step == 0
        assert int(row[6]) == (t + step) * 1000 - 1
        vals = [float(n) for n in row[1:5]]
        assert vals[1] == max(vals) and vals[2] == min(vals) and 0.0 < vals[2] <= vals[1] < 1.0e8
        seen.add(t)


def collect(client, symbol, venue, minutes):
    q = dict(symbol=symbol, interval=f"{minutes}m", startTime=BEGIN * 1000, endTime=END * 1000 - 1, limit=20)
    folder = DEST / "source"
    file = folder / f"{symbol}-{venue}-{minutes}.json"
    url = "/fapi/v1/" + ("klines" if venue == "trade" else "markPriceKlines")
    if not file.is_file():
        try:
            rows = request(client, url, q)
        except (httpx.HTTPError, ValueError):
            return None
        validate(rows, 60 * minutes)
        frozen(file, dict(query=q, rows=rows, received=time.time_ns() // 1000000, url=url))
        time.sleep(0.3)
    packet = read(file)
    assert q == packet["query"] and packet["url"] == url
    validate(packet["rows"], 60 * minutes)
    return file, packet["rows"]


def harvest():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    (DEST / "source").mkdir(parents=True, exist_ok=True)
    gap = tab(HOME / "marks-75/patched/missing.csv")
    affected = gap[gap.时刻.isin(SPEC["时间"])].合约.unique().tolist()
    assert "1000RATSUSDT" in affected and len(affected) == 17
    items = []
    missing = []
    evidence = {}
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=10.0) as client:
        for symbol in sorted(affected):
            for venue, minutes in [("mark", 1), ("mark", 3), ("mark", 5), ("trade", 1)]:
                got = collect(client, symbol, venue, minutes)
                if got is None:
                    missing.append([symbol, venue, minutes])
                    continue
                f, rows = got
                evidence[str(f.relative_to(DEST))] = digest(f)
                for row in rows:
                    stamp = int(row[0]) // 1000
                    items.append([symbol, venue, minutes, stamp, *row[1:5], int(row[6]), len(rows)])
                    if symbol == "1000RATSUSDT" and stamp <= SPEC["时间"][-1]:
                        print(items[-1], flush=True)
    if missing:
        raise RuntimeError(missing)
    file = DEST / "quotes.csv"
    write_csv(file, "合约 类别 周期 开始 开 高 低 收 到期 样本数".split(), items)
    frozen(
        DEST / "source.json", dict(plan=KEY, raw=evidence, script=digest(Path(__file__)), sheet=digest(file))
    )
    print("交叉核对", len(affected), len(evidence), len(items))


if __name__ == "__main__":
    harvest()
