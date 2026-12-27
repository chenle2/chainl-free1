from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import os
import numpy as np
import httpx
from sim.basket import timestamp
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_mark_archives import DIR, KEY, fetch, path, decode
from pressure_align_mark import OUT
from pressure_audit import tab
from live_inputs import request

GAPS = DIR / "gaps"


def observed(client, asset, day):
    a = timestamp(day)
    item = fetch(client, (asset, day))
    gathered = {}
    if item[2] == "核验":
        rows = decode(path(asset, day), day)
        for rec in rows:
            gathered[int(rec[0])] = rec[1:]
    matrix = np.full((1440, 4), np.nan)
    source = np.zeros(1440, np.int8)
    for t, v in gathered.items():
        i = (t - a) // 60
        assert 0 <= i < 1440
        matrix[i] = v
        source[i] = 1
    conflicts = []
    hashes = {}
    if not source.all():
        for i in (0, 720):
            if source[i : i + 720].all():
                continue
            begin = a + i * 60
            end = begin + 43200
            name = GAPS / "source" / asset / f"{begin}.json"
            if not name.exists():
                params = dict(
                    symbol=asset, interval="1m", startTime=begin * 1000, endTime=end * 1000 - 1, limit=720
                )
                data = request(client, "/fapi/v1/markPriceKlines", params)
                frozen(name, dict(params=params, rows=data))
                time.sleep(0.5)
            content = read(name)
            hashes[str(name.relative_to(GAPS))] = digest(name)
            assert content["params"]["symbol"] == asset
            seen = set()
            for row in content["rows"]:
                first = int(row[0])
                assert (
                    begin * 1000 <= first < end * 1000
                    and first % 60000 == 0
                    and int(row[6]) == first + 59999
                    and first not in seen
                )
                seen.add(first)
                j = (first // 1000 - a) // 60
                price = np.array(row[1:5], dtype=float)
                assert (
                    price.min() > 0.0
                    and np.isfinite(price).all()
                    and price.min() == price[2]
                    and price.max() == price[1]
                )
                if source[j] == 1:
                    discrepancy = np.max(abs(matrix[j] - price))
                    if discrepancy > 1.0e-8:
                        conflicts.append([asset, day, first // 1000, float(discrepancy)])
                else:
                    matrix[j] = price
                    source[j] = 2
    out = GAPS / (asset + "-" + day + ".npz")
    np.savez_compressed(out, time=a + 60 * np.arange(1440), bars=matrix, source=source)
    receipt = dict(file=out.name, archive=item[-1] if item[-1] else None, parts=hashes, digest=digest(out))
    return (
        [
            asset,
            day,
            item[2],
            int((source == 1).sum()),
            int((source == 2).sum()),
            int((source == 0).sum()),
            len(conflicts),
        ],
        receipt,
        conflicts,
    )


def main(n):
    assert 1 <= n <= 4
    uncovered = OUT / "missing.csv"
    assert read(OUT / "proof.json")["files"]["missing.csv"] == digest(uncovered)
    rows = tab(uncovered)
    jobs = sorted(set(zip(rows.合约, rows.日期, strict=True)))
    GAPS.mkdir(parents=True, exist_ok=True)
    answers = []
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            trust_env=False,
            timeout=22.0,
            limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
        ) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        for job in pool.map(lambda q: observed(client, *q), jobs):
            answers.append(job)
            if len(answers) % 12 == 0:
                print(len(answers), flush=True)
    report = GAPS / "availability.csv"
    write_csv(report, "合约 日期 日档 日档数 接口数 缺失 价格差异数".split(), [x[0] for x in answers])
    contradictions = GAPS / "differ.csv"
    write_csv(contradictions, "合约 日期 分钟 最大差".split(), [item for x in answers for item in x[2]])
    frozen(
        GAPS / "proof.json",
        dict(
            original=digest(OUT / "proof.json"),
            plan=KEY,
            source=digest(Path(__file__)),
            files={p.name: digest(p) for p in (report, contradictions)},
            catalog=[x[1] for x in answers],
        ),
    )
    print("补充", len(jobs), "仍缺", sum(x[0][5] for x in answers), "冲突", sum(len(x[2]) for x in answers))


if __name__ == "__main__":
    main(int(sys.argv[1]))
