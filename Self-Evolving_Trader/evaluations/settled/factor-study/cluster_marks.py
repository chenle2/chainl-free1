from pathlib import Path
import tempfile, json, os
from datetime import date
import httpx
import numpy as np
from microstructure.mark_prices import fetch, validate
from sim.group_ledger import frozen, read
from sim.basket import utc, timestamp
from weekday_check import FOLDER
import hashlib

BASE = FOLDER / "cases"


def main():
    with (
        tempfile.TemporaryDirectory() as folder,
        httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=32.0) as c,
    ):
        for when in ("2026-12-03", "2026-12-04", "2026-12-10", "2026-12-11", "2026-12-12"):
            url = f"https://data.binance.vision/data/futures/um/daily/markPriceKlines/EVAAUSDT/1m/EVAAUSDT-1m-{when}.zip"
            begin = timestamp(when)
            dest = BASE / f"mark-{when}.json"
            if not dest.exists():
                checksum, data = fetch(c, Path(folder) / (when + ".zip"), url, begin)
                frozen(dest, dict(day=when, url=url, source=checksum, prices=data.tolist()))
            sample = read(dest)
            validate(np.asarray(sample["prices"]), begin)
    for sub in sorted(BASE.glob("1*")):
        trial = read(sub / "observed.json")
        left = trial["start"]
        right = trial["end"]
        segment = np.concatenate([np.array(read(f)["prices"]) for f in sorted(BASE.glob("mark-*.json"))])
        period = segment[(segment[:, 0] >= left) & (segment[:, 0] < right)]
        assert len(period) == 2880 and np.all(np.diff(period[:, 0]) == 60)
        start = period[0, 1]
        end = period[-1, 4]
        drawdown = 1.0 - period[:, 4] / np.maximum.accumulate(np.r_[start, period[:, 4]])[1:]
        delta = 100.0 * (end / start - 1)
        event = next(v for v in trial["impact"] if v["symbol"] == "EVAAUSDT")
        baseline = 100.0 * (event["close"] / event["open"] - 1)
        output = dict(
            first=float(start),
            end=float(end),
            mark=float(delta),
            quote=float(baseline),
            bars=len(period),
            lowest=float(period[:, 3].min()),
            high=float(period[:, 2].max()),
            drawdown=float(drawdown.max()),
            trough=utc(period[drawdown.argmax(), 0]),
        )
        frozen(sub / "independent.json", output)
        print(utc(left), output)


if __name__ == "__main__":
    main()
