from __future__ import annotations
import csv
import io
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone, timedelta
from urllib.parse import quote
from zipfile import ZipFile
import hashlib
import time
import os
import httpx
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, ROOT

SOURCE = HOME / "external"
RAW = ROOT / "iteration/minute-fills/strategy-routing"
URL = "https://data.binance.vision/data/"
ORIGINS = {
    "premium": ("futures/um", "premiumIndexKlines"),
    "index": ("futures/um", "indexPriceKlines"),
    "spot": ("spot", "klines"),
}
BEGIN = datetime(2023, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 12, 25, tzinfo=timezone.utc)
ALIAS = {
    "1000BONKUSDT": "BONKUSDT",
    "1000FLOKIUSDT": "FLOKIUSDT",
    "1000PEPEUSDT": "PEPEUSDT",
    "1000SHIBUSDT": "SHIBUSDT",
}


def jobs(category):
    tasks = set()
    for y, o in CASES:
        archive = RAW / f"{y}-{o}.npz"
        assert digest(archive) == read(archive.with_suffix(".json"))["sha"]
        with np.load(archive, allow_pickle=False) as data:
            for stamp, symbols in zip(data["clock"][::24], data["symbols"][::24], strict=True):
                date = datetime.fromtimestamp(int(stamp), tz=timezone.utc)
                assert BEGIN <= date < END
                for x in symbols:
                    s = ALIAS.get(str(x), str(x)) if category == "spot" else str(x)
                    assert s.isalnum() and s.endswith("USDT")
                    prefix = date.strftime("%Y-%m-%d" if date.year == 2026 and date.month == 12 else "%Y-%m")
                    tasks.add((s, prefix))
                    if date.day <= 7:
                        previous = (date.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
                        tasks.add((s, previous))
    return sorted(tasks, key=lambda r: (r[0], r[1]))


def url(category, s, period):
    market, record = ORIGINS[category]
    selection = "daily" if len(period) > 7 else "monthly"
    quoted = quote(s, safe="")
    return f"{URL}{market}/{selection}/{record}/{quoted}/1h/{quoted}-1h-{period}.zip"


def location(category, s, period):
    return SOURCE / "raw" / category / s / f"{s}-1h-{period}.zip"


def normalized(rows, category, period):
    parsed = []
    first = int(
        datetime.strptime(period, "%Y-%m-%d" if len(period) > 7 else "%Y-%m")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    for k, row in enumerate(rows):
        if k == 0 and row[0].lower() in ("open_time", "open time"):
            continue
        if len(row) != 12:
            raise ValueError("行情列数有误")
        scale = 1000000 if int(row[0]) > 10**15 else 1000
        start, remain = divmod(int(row[0]), scale)
        if remain or start % 3600 or int(row[6]) + 1 != (start + 3600) * scale:
            raise ValueError("时间戳不符合整小时")
        if not first <= start < first + 86400 * (1 if len(period) > 7 else 31):
            raise ValueError("行情日期越界")
        status = [float(row[j]) for j in (1, 2, 3, 4, 5, 7, 9, 10)]
        op, high, low, close, volume, money, buy, active = status
        if not low <= min(op, close) <= max(op, close) <= high:
            raise ValueError("区间价格错误")
        if category != "premium" and low <= 0:
            raise ValueError("价格为零")
        if not (0 <= buy <= volume + 1e-6 and 0 <= active <= money + 1e-6):
            raise ValueError("主动成交量范围有误")
        parsed.append([start, *status])
    array = np.asarray(parsed, dtype=np.float64)
    if len(parsed) == 0 or not np.isfinite(array).all() or not np.all(np.diff(array[:, 0]) > 0):
        raise ValueError("空数据或时间未递增")
    return array


def decode(payload, category, period):
    with ZipFile(io.BytesIO(payload)) as zipped:
        files = zipped.infolist()
        assert len(files) == 1 and files[0].file_size < 2048 * 1024 and files[0].filename.endswith(".csv")
        body = zipped.read(files[0])
    return normalized(csv.reader(io.StringIO(body.decode("utf-8-sig"))), category, period)


def single(client, category, s, period):
    file = location(category, s, period)
    proof = file.with_suffix(".sha256")
    gone = file.with_suffix(".missing")
    if gone.exists() and not file.exists():
        return [s, period, "缺档", 0, 0, 0, None, None]
    cached = file.exists() and proof.exists()
    path = url(category, s, period)
    for attempt in range(4):
        try:
            if cached:
                payload = file.read_bytes()
                expected = proof.read_text().strip()
            else:
                r = client.get(path)
                if r.status_code == 404:
                    gone.parent.mkdir(parents=True, exist_ok=True)
                    if not gone.exists():
                        gone.write_text(f"404 {path}")
                    return [s, period, "缺档", 0, 0, 0, None, None]
                if r.status_code in (418, 429):
                    raise RuntimeError("请求受限，应暂停取数")
                r.raise_for_status()
                payload = r.content
                raw = client.get(path + ".CHECKSUM")
                if raw.status_code in (418, 429):
                    raise RuntimeError("校验请求受限")
                raw.raise_for_status()
                expected = raw.text.split()[0].lower()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("摘要不匹配")
            frame = decode(payload, category, period)
            if not cached:
                file.parent.mkdir(parents=True, exist_ok=True)
                part = file.with_suffix(".part")
                part.write_bytes(payload)
                os.replace(part, file)
                proof.write_text(expected)
            return [
                s,
                period,
                "核验通过",
                len(frame),
                int(frame[0, 0]),
                int(frame[-1, 0]),
                len(payload),
                expected,
            ]
        except (httpx.HTTPError, ValueError, AssertionError, IndexError, KeyError) as err:
            if cached or attempt >= 3:
                return [s, period, type(err).__name__ + " " + str(err)[:128], 0, 0, 0, None, None]
            time.sleep(1 + attempt * 2)
            continue
        finally:
            if not cached:
                time.sleep(0.25)
    raise AssertionError()


def main(category, n):
    assert category in ORIGINS and 1 <= n <= 6
    start = time.time()
    tasks = jobs(category)
    print("开始取数", category, len(tasks), n, flush=True)
    summary = []
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            trust_env=False,
            timeout=18.0,
            limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
        ) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        for first in range(0, len(tasks), 32):
            futures = [
                pool.submit(single, client, category, s, period) for s, period in tasks[first : first + 32]
            ]
            for f in as_completed(futures):
                summary.append(f.result())
            print(
                category,
                len(summary),
                sum(r[2] == "核验通过" for r in summary),
                sum(r[2] == "缺档" for r in summary),
                round(time.time() - start, 1),
                flush=True,
            )
    summary.sort()
    result = SOURCE / category
    result.mkdir(exist_ok=True, parents=True)
    out = result / "coverage.csv"
    write_csv(out, "合约 时段 结果 小时 起点 末小时 字节 摘要".split(), summary)
    report = dict(
        inputs=len(tasks),
        valid=sum(r[2] == "核验通过" for r in summary),
        missing=sum(r[2] == "缺档" for r in summary),
        errors=sum(r[2] not in ("缺档", "核验通过") for r in summary),
        code=digest(Path(__file__)),
        file=digest(out),
        hours=sum(r[3] for r in summary),
    )
    print(report)
    if report["errors"] == 0:
        frozen(result / "verified.json", report)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
