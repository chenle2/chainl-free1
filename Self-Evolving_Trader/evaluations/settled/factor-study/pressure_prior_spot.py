from __future__ import annotations
import os
import time
import sys
import io
import csv
from zipfile import ZipFile
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
import httpx
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME
from pressure_supplement import ALIAS, single, location, url, normalized

PLAN = HOME / "earlier-47.json"
KEY = "449ab31f4d460897fcf94a7acb43b34474bc11f8e08a08fc41667fda3d14228b"
TARGET = HOME / "earlier-47"
ARCHIVE = HOME.parent / "stress-2022"


def check():
    assert digest(PLAN) == KEY
    for name, h in read(PLAN)["inputs"].items():
        if digest(Path(name)) != h:
            raise ValueError(name)


def tasks():
    base = ARCHIVE / "strategy-inputs"
    manifest = read(base / "registry.json")
    result = set()
    for i in range(1, 13):
        month = f"2022-{i:02d}"
        first = datetime(2022, i, 1, tzinfo=timezone.utc)
        earlier = (first - timedelta(days=1)).strftime("%Y-%m")
        file = base / (month + ".npz")
        assert digest(file) == manifest["files"][file.name]
        with np.load(file, allow_pickle=False) as z:
            assert len(z["symbols"]) == 20 and z["clock"][0] == int(first.timestamp())
            for s in z["symbols"]:
                token = ALIAS.get(str(s), str(s))
                assert token.isalnum() and token.endswith("USDT")
                result.add((token, earlier))
                result.add((token, month))
    return sorted(result)


def repair(client, s, m):
    f = location("spot", s, m)
    if not f.exists():
        source = url("spot", s, m)
        raw = client.get(source).raise_for_status().content
        fingerprint = client.get(source + ".CHECKSUM").raise_for_status().text.split()[0].lower()
        assert sha256(raw).hexdigest() == fingerprint
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(raw)
        f.with_suffix(".sha256").write_text(fingerprint)
    assert digest(f) == f.with_suffix(".sha256").read_text().strip()
    with ZipFile(f) as archive:
        parts = archive.infolist()
        assert len(parts) == 1 and parts[0].file_size < 2097152
        text = archive.read(parts[0]).decode("utf-8-sig")
    rows = []
    dropped = []
    for row in csv.reader(io.StringIO(text)):
        first, last = int(row[0]), int(row[6])
        assert first % 3600000 == 0
        if first + 3600000 != last + 1:
            dropped.append([s, m, first, last, last + 1 - first, float(row[5])])
        else:
            rows.append(row)
    assert dropped
    clean = normalized(rows, "spot", m)
    output = TARGET / f"clean-{s}-{m}.npy"
    np.save(output, clean, allow_pickle=False)
    return [
        s,
        m,
        "过滤短时段",
        len(clean),
        int(clean[0, 0]),
        int(clean[-1, 0]),
        f.stat().st_size,
        digest(output),
    ], dropped


def obtain(client, s, m, prior):
    if (s, m) in prior:
        return repair(client, s, m)
    row = single(client, "spot", s, m)
    if row[2] == "ValueError 时间戳不符合整小时":
        return repair(client, s, m)
    return row, []


def main(n):
    started = time.time()
    check()
    batches = tasks()
    print("所需现货", len(batches), len(set(k for k, _ in batches)), flush=True)
    assert 1 <= n <= 6
    TARGET.mkdir(exist_ok=True, parents=True)
    rows = []
    dropped = []
    prior = set()
    old = TARGET / "spot.csv"
    if old.exists():
        content = old.read_bytes()
        initial = TARGET / "first-check.csv"
        if not initial.exists():
            initial.write_bytes(content)
        prior = {
            (s, m)
            for s, m, state, *rest in csv.reader(io.StringIO(content.decode("utf-8-sig")))
            if "时间戳" in state or "过滤" in state
        }
    with (
        httpx.Client(
            proxy=os.environ["CHAINL_MARKET_PROXY"],
            timeout=19.0,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=n, max_connections=n),
        ) as client,
        ThreadPoolExecutor(max_workers=n) as pool,
    ):
        for i in range(0, len(batches), 32):
            stage = [pool.submit(obtain, client, s, m, prior) for s, m in batches[i : i + 32]]
            for f in stage:
                item, rejected = f.result()
                rows.append(item)
                dropped.extend(rejected)
            print(len(rows), sum(r[2] == "核验通过" for r in rows), time.time() - started, flush=True)
    failures = [r for r in rows if r[2] not in ("核验通过", "缺档", "过滤短时段")]
    audit = TARGET / "spot.csv"
    write_csv(audit, "现货 月份 核验 行数 首时 末时 大小 摘要".split(), rows)
    invalid = TARGET / "exclusions.csv"
    write_csv(invalid, "现货 月份 开始 毫秒截止 持续毫秒 交易量".split(), sorted(dropped))
    if failures:
        raise ValueError(failures[:5])
    frozen(
        TARGET / "spot.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            table=digest(audit),
            exclusions=digest(invalid),
            dropped=len(dropped),
            count=len(rows),
            missing=sum(r[2] == "缺档" for r in rows),
        ),
    )
    print(len(rows), sum(r[2] == "缺档" for r in rows), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
