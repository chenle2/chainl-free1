from minute_table import DATA, digest, frozen, read, timestamp
from microstructure.transactions import request_archive
from pathlib import Path
from zipfile import ZipFile
import httpx, os, time, sys

INDIVIDUAL = DATA / "individual"


def raw_archive(client, symbol, day):
    assert symbol.isalnum() and symbol.endswith("USDT") and timestamp(day) % 86400 == 0
    key = f"{symbol}-trades-{day}.zip"
    final = INDIVIDUAL / key
    meta = final.with_suffix(".json")
    url = f"https://data.binance.vision/data/futures/um/daily/trades/{symbol}/{key}"
    if final.exists() and meta.exists():
        proof = read(meta)
        assert proof["url"] == url and proof["sha256"] == digest(final)
        return final, proof
    INDIVIDUAL.mkdir(exist_ok=True)
    temp = final.with_suffix(".part")
    for i in range(3):
        try:
            sha = request_archive(client, url, temp)
            break
        except httpx.HTTPError as error:
            if i == 2 or (
                isinstance(error, httpx.HTTPStatusError)
                and error.response.status_code in (403, 404, 418, 429)
            ):
                raise
            time.sleep(2 + i)
    with ZipFile(temp) as z, z.open(z.namelist()[0]) as stream:
        assert len(z.namelist()) == 1
        header = stream.readline(200).decode().strip().split(",")
        first = stream.readline(200).decode().strip().split(",")
        assert len(first) == len(header) == 6
        assert timestamp(day) <= int(first[4]) // 1000 < timestamp(day) + 86400
        assert first[5].lower() in ("true", "false")
    temp.replace(final)
    proof = dict(url=url, sha256=sha, bytes=final.stat().st_size, header=header, first=first)
    frozen(meta, proof)
    time.sleep(0.25)
    return final, proof


if __name__ == "__main__":
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], timeout=48.0, trust_env=False) as client:
        print(raw_archive(client, sys.argv[1], sys.argv[2]))
