from __future__ import annotations
from individual_store import raw_archive, INDIVIDUAL
from minute_table import OUT, DATA, read, timestamp, utc, digest, frozen, POOLS
from microstructure.transactions import request_archive
from zipfile import ZipFile
from pathlib import Path
import sys, os, time, httpx

AGG = DATA / "agg-confirm"


def covered():
    chosen = {}
    for name, day in read(OUT / "trade-plan.json")["items"]:
        chosen.setdefault(day, set()).add(name)
    extras = []
    daily = []
    for day, symbols in sorted(chosen.items()):
        roots = POOLS[int(day[:4])]
        first = timestamp(day)
        full = set(symbols)
        if len(symbols) == 20:
            pool = read(roots / "pool.json")
            bars = read(roots / "bars.json")
            for c in pool["cohorts"]:
                if 0 <= timestamp(c["asof"]) - first <= 40 * 86400:
                    for s in c["symbols"][:20]:
                        if bars[s]["start"] <= first and bars[s]["end"] >= first + 86400 - 3600:
                            full.add(s)
        for s in sorted(full):
            if s not in symbols:
                extras.append([s, day])
            daily.append([s, day])
    return extras, sorted(daily, key=lambda r: (r[1] != "2024-10-28", r[0] != "BTCUSDT", r[1], r[0]))


def grouped(client, s, d):
    key = f"{s}-aggTrades-{d}.zip"
    assert s.isalnum() and s.endswith("USDT") and timestamp(d) % 86400 == 0
    url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{key}"
    path = AGG / key
    proof = path.with_suffix(".json")
    if path.exists() and proof.exists():
        meta = read(proof)
        assert meta["url"] == url and meta["digest"] == digest(path)
        return meta
    work = path.with_suffix(".part")
    for trial in range(3):
        try:
            sha = request_archive(client, url, work)
            break
        except httpx.HTTPError as err:
            if (
                trial == 2
                or isinstance(err, httpx.HTTPStatusError)
                and err.response.status_code in (403, 404, 418, 429)
            ):
                raise
            time.sleep(2 + 2 * trial)
    with ZipFile(work) as z, z.open(z.namelist()[0]) as f:
        fields = f.readline(200).decode().strip().split(",")
        line = f.readline(200).decode().strip().split(",")
        assert (
            7 <= len(fields) == len(line)
            and timestamp(d) * 1000 <= int(line[5]) < (timestamp(d) + 86400) * 1000
        )
    work.replace(path)
    meta = dict(url=url, digest=sha, fields=fields, start=line, bytes=path.stat().st_size)
    frozen(proof, meta)
    time.sleep(0.24)
    return meta


def main(cutoff):
    AGG.mkdir(exist_ok=True)
    extras, allpairs = covered()
    print("需扩充", len(extras), "交叉验证", len(allpairs), flush=True)
    frozen(
        OUT / "trade-plan-extra.json",
        dict(
            previous=digest(OUT / "trades-by-day.json"),
            warmup=extras,
            checks=allpairs,
            method="原编号规则下拒绝缺号及金额不符的档案。新增独立检查，逐笔记录按价、量、方向与聚合成交档案配对，按分钟和小时比较；单列跨分钟交易、缺号、重复和数据源不一致。保留早期受影响的40日信号输入。",
        ),
    )
    with httpx.Client(
        timeout=httpx.Timeout(40.0, connect=8.0), proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False
    ) as c:
        for tag, items in [("warmup", extras), ("agg", allpairs)]:
            evidence = []
            for s, d in items:
                if time.time() > cutoff:
                    print("保留行情时间", tag, len(evidence))
                    return
                proof = raw_archive(c, s, d)[1] if tag == "warmup" else grouped(c, s, d)
                evidence.append([s, d, proof])
                if len(evidence) % 8 == 0 or len(evidence) == 1:
                    print(tag, len(evidence), s, d, sum(x[2]["bytes"] for x in evidence), flush=True)
            frozen(OUT / f"{tag}-confirm.json", evidence)
            print("完成", tag, len(items), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
