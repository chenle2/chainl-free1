import io, csv, os, tempfile
from zipfile import ZipFile
from pathlib import Path
from contextlib import closing
import sqlite3, zlib
import httpx, numpy as np
from microstructure.positioning import FIELDS, decode
from microstructure.transactions import request_archive
from assemble import ROOT
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.basket import timestamp, utc
from sim.rate_audit import write_csv

PATH = ROOT / "iteration/validation-2022"


def main():
    receipt = read(PATH / "inputs.json")
    checks = {(r[0], r[1]): r[2] for r in receipt}
    chosen = [
        ("BTCUSDT", d)
        for d in ("2022-01-15", "2022-04-10", "2022-06-14", "2022-08-16", "2022-10-22", "2022-12-20")
    ] + [("ETHUSDT", "2022-08-16"), ("SOLUSDT", "2022-08-16")]
    details = []
    monthly = {}
    with closing(
        sqlite3.connect((PATH / "positioning.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        for s, d, h, buf in db.execute("SELECT symbol,day,digest,samples from readings order by day,symbol"):
            assert h == checks[s, d]
            v = np.frombuffer(zlib.decompress(buf), dtype="<f4").reshape(288, 6)
            metric = monthly.setdefault(utc(d)[:7], np.zeros(7, dtype=int))
            metric[0] += len(v)
            metric[1:] += np.isfinite(v).sum(0)
        with (
            httpx.Client(
                proxy=os.environ.get("CHAINL_MARKET_PROXY"), trust_env=False, timeout=18.0
            ) as client,
            tempfile.TemporaryDirectory() as tmp,
        ):
            for s, day in chosen:
                d = timestamp(day)
                assert (s, d) in checks
                url = f"https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{day}.zip"
                file = Path(tmp) / "source.zip"
                for k in range(3):
                    try:
                        h = request_archive(client, url, file)
                        break
                    except (httpx.HTTPError, ValueError):
                        if k == 2:
                            raise
                assert h == checks[s, d]
                original = file.read_bytes()
                readings, _ = decode(original, s, d)
                with ZipFile(io.BytesIO(original)) as z:
                    data = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode("utf-8-sig"))))
                column = [r[FIELDS[3]] for r in data]
                missing = sum(v in ("", "NaN", "null") for v in column)
                zero = sum(v not in ("", "NaN", "null") and float(v) <= 0.0 for v in column)
                dbrow = db.execute(
                    "SELECT samples from readings WHERE symbol=? and day=?", (s, d)
                ).fetchone()[0]
                assert readings.tobytes() == zlib.decompress(dbrow)
                details.append(
                    [s, day, len(data), missing, zero, int(np.isfinite(readings[:, 3]).sum()), column[0], h]
                )
    write_csv(
        PATH / "raw-check.csv",
        ["合约", "日期", "原行数", "缺失值", "非正值", "可用值", "首行原值", "原压缩包摘要"],
        details,
    )
    write_csv(PATH / "field-coverage.csv", ["日期", "预期值", *FIELDS], [[m, *v] for m, v in monthly.items()])
    frozen(
        PATH / "field-evidence.json",
        dict(
            raw=digest(PATH / "raw-check.csv"),
            monthly=digest(PATH / "field-coverage.csv"),
            inputs=digest(PATH / "inputs.json"),
        ),
    )
    print([r[:6] for r in details])


if __name__ == "__main__":
    main()
