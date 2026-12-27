from __future__ import annotations
from pathlib import Path
import hashlib
import time
import os
import sys
import csv
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import httpx
from pressure_supplement import SOURCE, ORIGINS, ALIAS, location, decode, normalized
from pressure_inputs import load_data, CASES
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.rotation_select import shift
from sim.rate_audit import write_csv


def retrieve(product, symbol, period):
    if product not in ("premium", "index"):
        raise ValueError(product)
    directory = SOURCE / "complement" / product
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / f"{symbol}-{period}.json"
    if dest.exists():
        return read(dest)["rows"]
    start = timestamp(period + "-01")
    stop = shift(start, 1)
    key = "pair" if product == "index" else "symbol"
    url = "https://fapi.binance.com/fapi/v1/" + ORIGINS[product][1]
    with httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=14.0) as client:
        for i in range(3):
            response = client.get(
                url,
                params={
                    key: symbol,
                    "interval": "1h",
                    "startTime": start * 1000,
                    "endTime": stop * 1000 - 1,
                    "limit": 1000,
                },
            )
            if response.status_code != 200:
                print("接口响应", product, period, response.status_code, response.text[:96], flush=True)
                if response.status_code < 500:
                    return []
                time.sleep(i + 1)
                continue
            rows = response.json()
            if not isinstance(rows, list) or not rows:
                return []
            rows = [list(map(str, r)) for r in rows]
            parsed = normalized(rows, product, period)
            if parsed[0, 0] < start or parsed[-1, 0] >= stop:
                raise ValueError("补充数据超界")
            frozen(
                dest,
                dict(
                    symbol=symbol,
                    period=period,
                    url=str(response.request.url),
                    rows=rows,
                    received=time.time_ns() // 1000000,
                    hash=hashlib.sha256(response.content).hexdigest(),
                ),
            )
            print("核验补充", product, symbol, period, len(parsed), flush=True)
            return rows
    return []


def validate(product):
    folder = SOURCE / product
    proof = read(folder / "verified.json")
    assert digest(folder / "coverage.csv") == proof["file"]
    assert proof["code"] == digest(Path(__file__).with_name("pressure_supplement.py"))
    metadata = {}
    with (folder / "coverage.csv").open(encoding="utf-8-sig") as f:
        for s, month, result, _, _, _, _, ref in list(csv.reader(f))[1:]:
            if result == "核验通过":
                file = location(product, s, month)
                assert digest(file) == ref
                metadata[s, month] = ("archive", ref)
            else:
                assert result == "缺档"
                found = retrieve(product, s, month) if product != "spot" else []
                if found:
                    fpath = SOURCE / "complement" / product / f"{s}-{month}.json"
                    metadata[s, month] = ("rest", digest(fpath))
                else:
                    metadata[s, month] = ("none", None)
    return metadata


INPUT = {}


@lru_cache(maxsize=256)
def frame(product, s, period):
    known, sha = INPUT[s, period]
    if known == "none":
        return np.empty((0, 9))
    if known == "archive":
        f = location(product, s, period)
        payload = f.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == sha
        return decode(payload, product, period)
    f = SOURCE / "complement" / product / f"{s}-{period}.json"
    assert digest(f) == sha
    return normalized(read(f)["rows"], product, period)


def run(job):
    product, y, o = job
    data = load_data(y, o, False)
    standard = SOURCE / product
    slot = standard / f"{y}-{o}.npz"
    # 多留一周用于月初信号，横截面名单始终按当月排名。
    output = np.full((12, 914, 20, 6), np.nan)
    rows = []
    for i, (a, b) in enumerate(data.spans):
        count = b - a
        before = int(data.clock[a]) - 170 * 3600
        ticks = np.arange(before, int(data.clock[b - 1]) + 3600, 3600)
        periods = sorted(set(utc(x)[:10] if utc(x).startswith("2026-12") else utc(x)[:7] for x in ticks))
        assert len(ticks) == count + 170 and len(ticks) <= 914
        for col, code in enumerate(data.symbols[a]):
            s = ALIAS.get(code, code) if product == "spot" else code
            active = data.series[i, 790 : 960 + count, col, 8] > 0.0
            p = data.series[i, 790 : 960 + count, col, 3]
            collected = np.vstack([frame(product, s, key) for key in periods])
            if len(collected) > 0:
                assert (np.diff(collected[:, 0]) > 0.0).all()
            prices = collected[(collected[:, 0] >= before) & (collected[:, 0] <= ticks[-1])]
            idx = ((prices[:, 0] - before) / 3600.0).astype(int)
            assert np.array_equal(ticks[idx], prices[:, 0])
            price_scale = 1000.0 if s != code else 1.0
            output[i, idx, col, :4] = prices[:, 1:5] * price_scale
            output[i, idx, col, 4] = prices[:, 6]
            output[i, idx, col, 5] = prices[:, 8]
            array = output[i, : len(ticks), col]
            ok = np.isfinite(array[:, 3]) & active
            unusual = np.zeros(len(ticks), dtype=bool)
            if product != "premium":
                unusual = (abs(np.log(array[:, 3] / p)) > 0.5) & ok
                if product == "spot":
                    array[unusual] = np.nan
            current = active[168 : 168 + count]
            has = np.isfinite(array[168 : 168 + count, 3]) & current
            rows.append(
                [
                    y,
                    o,
                    utc(data.clock[a])[:7],
                    code,
                    s,
                    int(current.sum()),
                    int(has.sum()),
                    int(unusual.sum()),
                    int(ok.sum()),
                    int(active.sum()),
                ]
            )
    np.savez_compressed(
        slot, values=output, spans=data.spans, symbols=data.symbols[data.spans[:, 0]], clock=data.clock
    )
    with np.load(slot, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["values"], output)
    return slot.name, digest(slot), rows


def main(category):
    INPUT.update(validate(category))
    location = SOURCE / category
    manifest = location / "aligned.json"
    assert not manifest.exists()
    data = {}
    report = []
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(run, (category, y, o)) for y, o in CASES]):
            label, receipt, rows = f.result()
            data[label] = receipt
            report.extend(rows)
    usage = location / "mapped.csv"
    write_csv(usage, "年 递补 期间 合约 数据源 时段 可用 异常 已知样本 全时段".split(), sorted(report))
    data[usage.name] = digest(usage)
    records = [v for v in report if v[1] == 0]
    prepared = dict(
        program=digest(Path(__file__)),
        archive=digest(location / "verified.json"),
        available=sum(v[6] for v in records),
        active=sum(v[5] for v in records),
        outliers=sum(v[7] for v in records),
        inputs=[[s, k, *v] for (s, k), v in sorted(INPUT.items())],
        files=data,
    )
    frozen(manifest, prepared)
    print(category, prepared["available"], prepared["active"], prepared["outliers"], digest(manifest))


if __name__ == "__main__":
    main(sys.argv[1])
