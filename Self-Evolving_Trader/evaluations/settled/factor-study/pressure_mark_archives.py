from __future__ import annotations
import sys
import os
import time
import csv
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from hashlib import sha256
from zipfile import ZipFile, BadZipFile
import httpx
import numpy as np
from pressure_audit import HOME
from pressure_prepared import load_cache
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.regime_observation import digest

KEY = "aaf37db9118c91516e337ab4c23c9d12f13103ede4e91cc99fa8b5246eb3e6eb"
PLAN = HOME / "marks-75.json"
DIR = HOME / "marks-75"
DEPOT = DIR / "archives"


def check():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())


def tasks():
    result = set()
    for key, (src, *_) in load_cache().items():
        for start, stop in src.spans:
            month = utc(src.clock[start])[:7]
            periods = [utc(t)[:10] for t in src.clock[start:stop:24]] if month == "2026-12" else [month]
            for name in src.symbols[start]:
                assert str(name).isalnum() and name.endswith("USDT")
                for period in periods:
                    result.add((str(name), period))
    return sorted(result, key=lambda v: (v[1], v[0]))


def url(name, period):
    kind = "daily" if len(period) == 10 else "monthly"
    token = quote(name, safe="")
    return f"https://data.binance.vision/data/futures/um/{kind}/markPriceKlines/{token}/1m/{token}-1m-{period}.zip"


def path(name, period):
    return DEPOT / name / (period + ".zip")


def decode(file, period):
    with ZipFile(file) as zipped:
        parts = zipped.infolist()
        assert len(parts) == 1 and parts[0].file_size < 32000000
        stream = io.TextIOWrapper(zipped.open(parts[0]), encoding="utf-8-sig")
        rows = np.array(
            [
                [float(v) for v in [r[0], r[1], r[2], r[3], r[4], r[6]]]
                for k, r in enumerate(csv.reader(stream))
                if k or r[0].isdigit()
            ],
            dtype=float,
        )
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
        raise ValueError("分钟字段缺失")
    scale = 1.0e6 if rows[0, 0] > 1.0e15 else 1000.0
    assert np.all(rows[:, 0] % (60 * scale) == 0.0) and np.all(rows[:, 5] - rows[:, 0] == 60 * scale - 1.0)
    rows[:, 0] /= scale
    assert np.all(np.diff(rows[:, 0]) > 0.0)
    date = datetime.strptime(period, "%Y-%m-%d" if len(period) == 10 else "%Y-%m").replace(
        tzinfo=timezone.utc
    )
    assert rows[0, 0] >= date.timestamp() and utc(int(rows[-1, 0])).startswith(period)
    bars = rows[:, 1:5]
    valid = (
        (np.min(bars, axis=1) > 0)
        & (np.max(bars, axis=1) == bars[:, 1])
        & (np.min(bars, axis=1) == bars[:, 2])
    )
    if not valid.all():
        raise ValueError("标记价格不在有效区间")
    return rows[:, :5]


class Limit(Exception):
    pass


def fetch(client, item):
    symbol, period = item
    target = path(symbol, period)
    digest_file = target.with_suffix(".sha")
    missing = target.with_suffix(".missing")
    remote = url(symbol, period)
    if missing.exists() and not target.is_file():
        return [symbol, period, "无档案", 0, 0, 0, 0, ""]
    known = target.is_file() and digest_file.is_file()
    for attempt in range(4):
        try:
            if known:
                expected = digest_file.read_text().strip()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                proof = client.get(remote + ".CHECKSUM")
                if proof.status_code == 404:
                    missing.write_text("404 " + remote)
                    return [symbol, period, "无档案", 0, 0, 0, 0, ""]
                if proof.status_code in (429, 418):
                    raise Limit("归档请求受限")
                proof.raise_for_status()
                expected = proof.text.split()[0].lower()
                assert len(expected) == 64
                content = client.get(remote)
                if content.status_code in (429, 418):
                    raise Limit("下载请求受限")
                content.raise_for_status()
                assert sha256(content.content).hexdigest() == expected
                part = target.with_suffix(".partial")
                part.write_bytes(content.content)
                part.replace(target)
                digest_file.write_text(expected)
            assert digest(target) == expected
            sample = decode(target, period)
            return [
                symbol,
                period,
                "核验",
                len(sample),
                int(sample[0, 0]),
                int(sample[-1, 0]),
                target.stat().st_size,
                expected,
            ]
        except (httpx.HTTPError, AssertionError, ValueError, IndexError, BadZipFile) as exc:
            if known or attempt == 3:
                return [symbol, period, "异常 " + type(exc).__name__ + " " + str(exc)[:90], 0, 0, 0, 0, ""]
            time.sleep(1.0 + attempt * 1.5)
        finally:
            if not known:
                time.sleep(0.3)
    raise ValueError()


def main(mode, workers):
    assert 1 <= workers <= 6 and mode in ("pilot", "collect")
    check()
    start = time.time()
    items = tasks()
    if mode == "pilot":
        items = [
            ("BTCUSDT", "2022-01"),
            ("LUNAUSDT", "2022-05"),
            ("ETHUSDT", "2023-09"),
            ("BTCUSDT", "2025-10"),
            ("LABUSDT", "2026-07"),
            ("BTCUSDT", "2026-12-24"),
        ]
    print("归档文件数", len(items), flush=True)
    responses = []
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            trust_env=False,
            timeout=32.0,
            limits=httpx.Limits(max_keepalive_connections=workers, max_connections=workers),
        ) as client,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for first in range(0, len(items), workers * 6):
            futures = [pool.submit(fetch, client, x) for x in items[first : first + workers * 6]]
            for f in as_completed(futures):
                responses.append(f.result())
            print(len(responses), sum(k[2] == "核验" for k in responses), time.time() - start, flush=True)
    output = DIR / (mode + ".csv")
    write_csv(output, "合约 时段 核对 行数 起始 最后 大小 摘要".split(), sorted(responses))
    print(
        "归档",
        len(responses),
        sum(r[3] for r in responses),
        sum(r[6] for r in responses),
        time.time() - start,
    )
    if mode == "pilot":
        for r in sorted(responses):
            print(r[:7])
        return
    if any(r[2].startswith("异常") for r in responses):
        raise ValueError("存在未经验证的档案")
    frozen(
        DIR / "sources.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            table=digest(output),
            count=len(responses),
            seconds=time.time() - start,
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
