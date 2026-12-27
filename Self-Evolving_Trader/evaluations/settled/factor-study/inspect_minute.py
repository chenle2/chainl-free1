import os, zipfile, tempfile, httpx
from pathlib import Path
from microstructure.transactions import request_archive
from assemble import ROOT
from sim.group_ledger import frozen

dest = ROOT / "iteration/minute-fills"
dest.mkdir(exist_ok=True)
output = {}
with (
    tempfile.TemporaryDirectory() as directory,
    httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=15) as client,
):
    for period, sym in [("2024-01", "BTCUSDT"), ("2025-04", "ETHUSDT"), ("2026-12-11", "EVAAUSDT")]:
        freq = "monthly" if len(period) == 7 else "daily"
        name = f"{sym}-1m-{period}.zip"
        url = f"https://data.binance.vision/data/futures/um/{freq}/klines/{sym}/1m/{name}"
        f = Path(directory) / name
        checksum = request_archive(client, url, f)
        with zipfile.ZipFile(f) as z, z.open(z.namelist()[0]) as stream:
            header = stream.readline().decode().strip()
            first = stream.readline().decode().strip()
        print(name, f.stat().st_size, header, first, flush=True)
        output[name] = dict(header=header, first=first, sha=checksum, size=f.stat().st_size, url=url)
frozen(dest / "columns.json", output)
