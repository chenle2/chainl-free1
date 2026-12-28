from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import os
import httpx
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from individual_store import raw_archive
from collect_2022 import artifact
from cross_tapes import AGG

ROOT = HOME / "trade-crosscheck-105"
PLAN = ROOT.with_suffix(".json")
KEY = "6ccc08a44f1eb3e260a35bb968d82c293cb1f0c15f9bdf5c3d268dc8e506d06a"
SPEC = read(PLAN)["design"]
OLD = HOME / "shock-tape-102"


def roster():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert digest(OLD / "difference.csv") == read(OLD / "proof.json")["files"]["difference.csv"]
    days = tab(OLD / "difference.csv")
    assert list(days.日期.unique()) == [SPEC["日期"]]
    names = sorted(set(days.合约) | set(SPEC["追加"]))
    assert len(names) == 20
    return names


def job(client, task):
    coin, date, kind = task
    if kind == "trades":
        path, meta = raw_archive(client, coin, date)
        proof = meta["sha256"]
    elif kind == "aggTrades":
        dest = AGG / f"{coin}-aggTrades-{date}.zip"
        name = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{coin}/{dest.name}"
        path = ROOT / "aggregate" / dest.name
        if dest.exists() and dest.with_suffix(".json").exists():
            code = read(dest.with_suffix(".json"))
            if code.get("digest") == digest(dest) and code.get("url") == name:
                return [*task, str(dest), code["digest"], dest.stat().st_size]
        proof = artifact(client, path, name)
    else:
        raise ValueError(kind)
    assert len(proof) == 64 and proof == digest(path)
    return [*task, str(path), proof, path.stat().st_size]


def collect(index):
    start = time.time()
    assert 0 <= index <= 5
    date = utc(timestamp(SPEC["日期"]) + index * 86400)[:10]
    names = roster()
    (ROOT / "aggregate").mkdir(exist_ok=True, parents=True)
    tasks = [(asset, date, k) for k in ("trades", "aggTrades") for asset in names]
    finished = {}
    problems = []
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            timeout=60.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
        ) as client,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        pending = {pool.submit(job, client, k): k for k in tasks}
        for future in as_completed(pending):
            key = pending[future]
            try:
                finished[key] = future.result()
            except (httpx.HTTPError, ValueError, AssertionError) as error:
                problems.append([*key, type(error).__name__])
                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code in (403, 418, 429):
                    for other in pending:
                        other.cancel()
                    raise
            print(len(finished), len(problems), *key, time.time() - start, flush=True)
    path = ROOT / date
    path.mkdir(parents=True, exist_ok=True)
    log = path / "sources.csv"
    issues = path / "unavailable.csv"
    write_csv(log, "合约 交易日 类型 文件 摘要 字节".split(), [finished[k] for k in tasks if k in finished])
    write_csv(issues, "合约 日期 类型 原因".split(), problems)
    assert not problems and len(finished) == 40
    frozen(
        path / "acquired.json",
        dict(
            plan=KEY, program=digest(Path(__file__)), roster=names, archive=digest(log), errors=digest(issues)
        ),
    )
    print("文件核对完成", date, len(finished), sum(r[5] for r in finished.values()), time.time() - start)


if __name__ == "__main__":
    collect(int(sys.argv[1]))
