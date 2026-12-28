from __future__ import annotations
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx
from pressure_audit import HOME, tab
from individual_store import raw_archive
from record_2022 import day_path, first_record
from collect_2022 import artifact
from sim.basket import utc, timestamp
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "shock-tape-102"
PLAN = DEST.with_suffix(".json")
KEY = "196c7da256809d9320ca5a72288eea4b7cd9226d0d46779e3abca436199953d2"
SPEC = read(PLAN)["design"]
ORIGIN = HOME / "shock-recovery-88"


def universe():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    f = ORIGIN / "outcomes.csv"
    assert digest(f) == read(ORIGIN / "proof.json")["files"][f.name]
    entries = tab(f)
    needed = set()
    for r in entries[(entries.递补 == 0) & (entries.规则 == 0)].itertuples():
        day = r.事件起点 // 86400 * 86400
        for sec in range(day, r.末次警告 + 1, 86400):
            needed.add((r.合约, utc(sec)[:10]))
    needed.update(tuple(pair) for pair in SPEC["补充"])
    assert all(s.endswith("USDT") and s.isalnum() and utc(timestamp(d))[:10] == d for s, d in needed)
    return sorted(needed, key=lambda k: (k[1], k[0]))


def raw(client, task):
    s, day = task
    name = f"{s}-trades-{day}.zip"
    url = SPEC["来源"] + s + "/" + name
    if day.startswith("2022"):
        f = day_path(s, day, "trades")
        signature = artifact(client, f, url)
        if len(signature) != 64:
            raise ValueError(signature)
    else:
        f, ref = raw_archive(client, s, day)
        assert ref["url"] == url
        signature = ref["sha256"]
    assert digest(f) == signature
    columns, row = first_record(f)
    assert len(row) == 6 and row[5].lower() in ("true", "false")
    assert timestamp(day) <= int(row[4]) // 1000 < timestamp(day) + 86400
    return [s, day, str(f), signature, f.stat().st_size, len(columns)]


def collect(n):
    start = time.time()
    assert n in (1, 2, 3)
    items = universe()
    DEST.mkdir(exist_ok=True, parents=True)
    schedule = DEST / "requested.json"
    if not schedule.exists():
        frozen(schedule, dict(study=KEY, created=int(time.time()), rows=[list(k) for k in items]))
    assert read(schedule)["rows"] == [list(k) for k in items]
    finished = {}
    missing = []
    print("公开逐笔明细", len(items), flush=True)
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            timeout=50.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
        ) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        candidates = {pool.submit(raw, client, k): k for k in items}
        for future in as_completed(candidates):
            k = candidates[future]
            try:
                finished[k] = future.result()
            except httpx.HTTPStatusError as e:
                missing.append([*k, e.response.status_code])
                if e.response.status_code in (429, 418, 403):
                    for waiting in candidates:
                        waiting.cancel()
                    raise
            except (httpx.HTTPError, ValueError) as e:
                missing.append([*k, type(e).__name__])
            print("已核", len(finished), len(missing), *k, round(time.time() - start, 1), flush=True)
    assert len(finished) + len(missing) == len(items)
    record = DEST / "sources.csv"
    gaps = DEST / "unavailable.csv"
    write_csv(
        record, "合约 日期 文件 摘要 字节 标题字段".split(), [finished[k] for k in items if k in finished]
    )
    write_csv(gaps, "合约 日期 原因".split(), missing)
    if not missing:
        frozen(
            DEST / "acquired.json",
            dict(
                signed=KEY,
                manifest=digest(schedule),
                program=digest(Path(__file__)),
                sources=digest(record),
                missing=digest(gaps),
            ),
        )
    print("公开文件", len(finished), sum(item[4] for item in finished.values()), "缺档", missing)


if __name__ == "__main__":
    collect(int(sys.argv[1]))
