from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile
import os
import sys
import time
import httpx
from pressure_audit import HOME
from sim.group_ledger import frozen, read
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from microstructure.transactions import request_archive

PLAN = HOME / "spot-inventory-110.json"
ROOT = PLAN.with_suffix("")
KEY = "18dd81a3c6790acbf5e1562a06db194d5142a555989c569dee0203cefc4bc884"
SPEC = read(PLAN)["design"]


def tasks():
    first = timestamp(SPEC["起始"])
    last = timestamp(SPEC["采购截止"])
    slots = sorted(
        {utc(s)[:7] if s < timestamp("2026-12-01") else utc(s)[:10] for s in range(first, last, 86400)}
    )
    return [(name, stamp) for stamp in slots for name in SPEC["标的"]]


def collect(client, key):
    coin, period = key
    file = ROOT / "archives" / f"{coin}-1m-{period}.zip"
    note = file.with_suffix(".json")
    kind = "monthly" if len(period) == 7 else "daily"
    url = SPEC["交易源"] + f"{kind}/klines/{coin}/1m/" + file.name
    if note.exists():
        record = read(note)
        assert record["url"] == url and record["sha256"] == digest(file)
        return [*key, file.name, record["sha256"], file.stat().st_size], None
    partial = file.with_suffix(".part")
    for trial in range(3):
        try:
            h = request_archive(client, url, partial)
            with ZipFile(partial) as packet:
                items = packet.infolist()
                assert (
                    len(items) == 1 and items[0].filename.endswith(".csv") and items[0].file_size < 32000000
                )
            assert digest(partial) == h
            partial.replace(file)
            frozen(note, dict(url=url, sha256=h, obtained=time.time_ns() // 1000000))
            return [*key, file.name, h, file.stat().st_size], None
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code in (418, 429, 403):
                raise
            if code == 404 or trial == 2:
                return None, [*key, "HTTP" + str(code)]
        except httpx.HTTPError as exc:
            if trial == 2:
                return None, [*key, type(exc).__name__]
        finally:
            time.sleep(0.32)
        time.sleep(2 * (trial + 1))
    raise RuntimeError("行情读取失败")


def run(n):
    started = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert 1 <= n <= 4
    schedule = tasks()
    (ROOT / "archives").mkdir(parents=True, exist_ok=True)
    outputs = {}
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            timeout=32.0,
            trust_env=False,
            limits=httpx.Limits(max_connections=n),
        ) as session,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        pending = {pool.submit(collect, session, k): k for k in schedule}
        for f in as_completed(pending):
            try:
                outputs[pending[f]] = f.result()
            except Exception:
                for future in pending:
                    future.cancel()
                raise
            if len(outputs) % 24 == 0:
                print("公开档案", len(outputs), len(schedule), pending[f], time.time() - started, flush=True)
    ok = [outputs[k][0] for k in schedule if outputs[k][0]]
    missing = [outputs[k][1] for k in schedule if outputs[k][1]]
    for label, entries, cols in [
        ("sources", ok, "交易对 时段 文件 摘要 字节"),
        ("absent", missing, "交易对 时段 原因"),
    ]:
        write_csv(ROOT / (label + ".csv"), cols.split(), entries)
    assert len(ok) + len(missing) == len(schedule)
    if not any(period < "2026-12-25" for _, period, _ in missing):
        frozen(
            ROOT / "received.json",
            dict(
                plan=KEY,
                program=digest(Path(__file__)),
                ok=digest(ROOT / "sources.csv"),
                missing=digest(ROOT / "absent.csv"),
            ),
        )
    print(len(ok), sum(r[-1] for r in ok), missing[:6], time.time() - started)


if __name__ == "__main__":
    run(int(sys.argv[1]))
