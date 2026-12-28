from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import sys
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from web import binance_spot
import pressure_cash_signal as cash
from pressure_restart_bars import BASE, END, NAMES, KEY


def spot(stamp):
    assert BASE < stamp < END and stamp % 3600 == 0
    place = cash.ROOT / "observations" / str(stamp)
    file = place / "observed.json"
    signature = digest(Path(cash.__file__))
    fingerprint = digest(Path(__file__))
    if not file.exists():
        assert stamp - 3600 < time.time() < stamp
        listing = binance_spot._get("/api/v3/exchangeInfo", {"showPermissionSets": "false"})
        active = {
            v["symbol"] for v in listing["symbols"] if v["status"] == "TRADING" and v["quoteAsset"] == "USDT"
        }
        assert "BTCUSDT" in active
        with ThreadPoolExecutor(max_workers=3) as pool:
            paths = list(pool.map(lambda name: cash.ticks(name, stamp, active), NAMES))
        items = {f.stem: digest(f) for f in paths}
        now = time.time_ns() // 1000000
        assert now < stamp * 1000
        frozen(
            file,
            dict(
                plan=KEY,
                collector=fingerprint,
                program=signature,
                received=now,
                boundary=stamp,
                stop=stamp - 3600,
                items=items,
                feed=digest(cash.SOURCE / "trial.json"),
            ),
        )
    proof = read(file)
    assert (
        proof["plan"] == KEY
        and proof["collector"] == fingerprint
        and proof["program"] == signature
        and list(proof["items"]) == list(NAMES)
    )
    valid = []
    for name, sha in proof["items"].items():
        source = place / (name + ".json")
        assert digest(source) == sha
        data = read(source)
        assert data["timestamp"] <= proof["received"] < stamp * 1000 and data["end"] == stamp - 3600
        if data["available"]:
            valid.append(name)
    print("现货核验通过", stamp, len(valid), sorted(set(NAMES) - set(valid)), digest(file))


if __name__ == "__main__":
    spot(int(sys.argv[1]))
