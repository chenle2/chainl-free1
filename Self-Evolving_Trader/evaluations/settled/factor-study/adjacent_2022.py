from __future__ import annotations
from pathlib import Path
import time
import os
import sys
import math
import httpx
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from record_2022 import HOME, FORMATS, day_path, url, artifact, LUNA, DAY, check
from checking_tape_2022 import GROUP, FIELDS, settings


def file(client, name, day, kind, proof):
    path = day_path(name, day, kind)
    code = artifact(client, path, url(name, day, kind))
    assert len(code) == 64, (name, day, kind, code)
    proof[str(path)] = code
    return path


def group(file):
    last = None
    with pd.read_csv(file, **settings(file, GROUP), chunksize=180000) as records:
        for batch in records:
            last = batch.iloc[-1]
    assert last is not None
    return last


def portion(file, first, last):
    data = []
    with pd.read_csv(file, **settings(file, FIELDS), chunksize=180000) as records:
        for batch in records:
            if batch.id.iloc[0] > last:
                break
            if batch.id.iloc[-1] < first:
                continue
            keep = batch[(batch.id >= first) & (batch.id <= last)]
            if len(keep):
                data.append(keep)
    assert data, (file, first, last)
    return pd.concat(data, ignore_index=True)


def cross(client, pair, prefix, proof):
    name, day = pair
    before = utc(timestamp(day) - DAY)[:10]
    ref = group(file(client, name, before, FORMATS[1], proof))
    first = int(ref.first_trade_id)
    last = int(ref.last_trade_id)
    a = portion(file(client, name, before, FORMATS[0], proof), first, last)
    b = portion(file(client, name, day, FORMATS[0], proof), first, last)
    rows = pd.concat([a, b], ignore_index=True)
    assert (rows.price == ref.price).all() and (rows.is_buyer_maker == ref.is_buyer_maker).all()
    assert (
        rows.id.is_monotonic_increasing
        and not rows.id.duplicated().any()
        and rows.time.is_monotonic_increasing
    )
    assert rows.id.iloc[0] == first and rows.id.iloc[-1] == last
    assert rows.time.iloc[0] == ref.transact_time and int(a.time.iloc[-1]) < timestamp(day) * 1000 <= int(
        b.time.iloc[0]
    )
    assert math.isclose(float(rows.qty.sum()), float(ref.quantity), rel_tol=1.0e-10, abs_tol=1.0e-7)
    if prefix is not None:
        assert len(b) == prefix
    return [
        name,
        day,
        before,
        first,
        last,
        int(rows.time.iloc[0]),
        int(rows.time.iloc[-1]),
        len(a),
        len(b),
        float(a.qty.sum()),
        float(b.qty.sum()),
        float(ref.quantity),
    ]


def run(route, until):
    check()
    assert route in ("direct", "proxy")
    proof = HOME / "examined.json"
    manifest = read(proof)
    assert manifest["criteria"] == digest(HOME / "trades-evidence.json")
    assert all(digest(HOME / k) == v for k, v in manifest["evidence"].items())
    verified = pd.read_csv(HOME / "matched.csv")
    assert verified.合约.nunique() > 0 and len(verified) == manifest["archives"]
    assert not verified.duplicated(subset=["合约", "日期"]).any()
    other = verified[(verified.合约 != LUNA[0]) | (verified.日期 != LUNA[1])]
    assert len(other) == len(verified) - 1
    luna = verified.loc[~verified.index.isin(other.index)].iloc[0]
    issues = HOME / "settlement/independent.json"
    ref = read(issues)
    assert ref["unpaired"] == luna.未归组逐笔 + luna.后一日归属 and ref["buy"] == ref["sell"]
    assert len(ref["price"]) == 1 and ref["first"] >= timestamp(LUNA[1] + "T15:30:00Z") * 1000
    assert (verified.不一致 == 0).all() and (verified.跨分钟组 == verified.核实跨分钟组).all()
    assert (other.未归组逐笔 == 0).all() and (other.后一日归属 == 0).all()
    prefixes = {(r.合约, r.日期): int(r.前一日归属) for r in verified.itertuples() if r.前一日归属}
    endings = {(r.合约, utc(timestamp(r.日期) + DAY)[:10]) for r in verified.itertuples() if r.跨日组合}
    assert verified.跨日组合.sum() == len(endings)
    required = sorted(prefixes.keys() | endings)
    print("跨日需核对", len(prefixes), len(endings), len(required), flush=True)
    sources = {str(issues): digest(issues)}
    rows = []
    with httpx.Client(
        trust_env=False, timeout=75.0, proxy=os.environ["CHAINL_MARKET_PROXY"] if route == "proxy" else None
    ) as client:
        for pair in required:
            if time.time() >= until:
                raise TimeoutError
            row = cross(client, pair, prefixes.get(pair), sources)
            rows.append(row)
            print(row[:9], flush=True)
    file = HOME / "boundaries.csv"
    write_csv(
        file,
        "合约 日期 前日 首编号 末编号 开始毫秒 结束毫秒 前日笔数 当日笔数 前日量 当日量 聚合量".split(),
        rows,
    )
    frozen(
        HOME / "boundary-proof.json",
        dict(
            criteria=digest(proof),
            code=digest(Path(__file__)),
            sources=sources,
            checks=len(rows),
            digest=digest(file),
        ),
    )
    print("跨日复核已完成", len(rows), int(verified.逐笔计数.sum()), int(verified.核实逐笔.sum()))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
