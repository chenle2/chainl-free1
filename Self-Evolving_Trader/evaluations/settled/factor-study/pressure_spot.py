from pathlib import Path
import csv
import os
import io
import hashlib
from zipfile import ZipFile
import time
import numpy as np
import httpx
from concurrent.futures import ThreadPoolExecutor, as_completed
from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_supplement import SOURCE, normalized, location, url, decode
from pressure_inputs import load_data, CASES
from sim.basket import utc
from pressure_supplement import ALIAS
from functools import lru_cache

DIR = SOURCE / "spot"
DEST = DIR / "clean"
FINGERPRINT = "a97c8ff5bfda02e98b27420f970efd377f58e602427a612e95795f0d258ad199"


def recover(client, s, p):
    for i in range(5):
        try:
            return validated(client, s, p)
        except httpx.TransportError:
            if i == 4:
                raise
            time.sleep(2**i)
    raise RuntimeError()


def validated(client, s, p):
    target = location("spot", s, p)
    if not target.exists():
        link = url("spot", s, p)
        response = client.get(link)
        response.raise_for_status()
        checksum = client.get(link + ".CHECKSUM").raise_for_status().text.split()[0].lower()
        assert hashlib.sha256(response.content).hexdigest() == checksum
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(response.content)
        target.with_suffix(".sha256").write_text(checksum)
        time.sleep(0.25)
    content = target.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    assert sha == target.with_suffix(".sha256").read_text().strip()
    with ZipFile(io.BytesIO(content)) as z:
        pieces = z.infolist()
        assert len(pieces) == 1 and pieces[0].file_size < 2048 * 1024
        raw = z.read(pieces[0]).decode("utf-8-sig")
    excluded = []
    keep = []
    for row in csv.reader(io.StringIO(raw)):
        start, end = int(row[0]), int(row[6])
        scale = 10**6 if start > 10**15 else 1000
        error = (start + 3600 * scale) - (end + 1)
        if error != 0:
            excluded.append([s, p, start, end, scale, error, float(row[5])])
            continue
        keep.append(row)
    data = normalized(keep, "spot", p)
    out = DEST / f"{s}-{p}.npy"
    np.save(out, data, allow_pickle=False)
    return [s, p, sha, out.name, digest(out), len(data)], excluded


RESOLVED = {}


@lru_cache(maxsize=200)
def read_one(s, day):
    label, sha = RESOLVED[s, day]
    if label == "missing":
        return np.empty((0, 9))
    if label == "archive":
        f = location("spot", s, day)
        assert digest(f) == sha
        return decode(f.read_bytes(), "spot", day)
    assert digest(DEST / label) == sha
    return np.load(DEST / label, allow_pickle=False)


def map_year(y, o):
    source = load_data(y, o, False)
    values = np.full((12, 914, 20, 6), np.nan)
    facts = []
    for i, (a, b) in enumerate(source.spans):
        start = int(source.clock[a]) - 170 * 3600
        times = np.arange(start, int(source.clock[b - 1]) + 3600, 3600)
        keys = sorted(set(utc(t)[:10] if utc(t).startswith("2026-12") else utc(t)[:7] for t in times))
        for j, code in enumerate(source.symbols[a]):
            s = ALIAS.get(code, code)
            alt = np.vstack([read_one(s, k) for k in keys])
            alt = alt[(alt[:, 0] >= start) & (alt[:, 0] <= times[-1])]
            idx = ((alt[:, 0] - start) / 3600).astype(int)
            assert np.array_equal(times[idx], alt[:, 0]) and len(set(idx)) == len(idx)
            values[i, idx, j, :4] = alt[:, 1:5] * (1000.0 if code != s else 1.0)
            values[i, idx, j, 4:6] = alt[:, [6, 8]]
            valid = source.series[i, 790 : 960 + b - a, j, 8] > 0
            last = source.series[i, 790 : 960 + b - a, j, 3]
            local = values[i, : len(valid), j]
            mismatch = np.abs(np.log(local[:, 3] / last)) > 0.5
            local[mismatch] = np.nan
            local[local[:, 4] <= 0] = np.nan
            on = valid[168:-2]
            matched = np.isfinite(local[168:-2, 3]) & on
            facts.append(
                [
                    y,
                    o,
                    utc(source.clock[a])[:7],
                    code,
                    s,
                    int(on.sum()),
                    int(matched.sum()),
                    int((mismatch & valid).sum()),
                ]
            )
    file = DEST / f"{y}-{o}.npz"
    np.savez_compressed(
        file,
        values=values,
        clock=source.clock,
        spans=source.spans,
        symbols=source.symbols[source.spans[:, 0]],
    )
    return facts, (file.name, digest(file))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    assert digest(DIR / "coverage.csv") == FINGERPRINT
    pending = []
    with (DIR / "coverage.csv").open(encoding="utf-8-sig") as f:
        for s, p, result, _, _, _, _, ref in list(csv.reader(f))[1:]:
            if result == "核验通过":
                RESOLVED[s, p] = "archive", ref
            elif result == "缺档":
                RESOLVED[s, p] = "missing", None
            else:
                assert result == "ValueError 时间戳不符合整小时"
                pending.append((s, p))
    events = []
    verified = []
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=17.0) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        for f in as_completed([pool.submit(recover, client, s, p) for s, p in pending]):
            vals, rows = f.result()
            RESOLVED[vals[0], vals[1]] = vals[3], vals[4]
            events.extend(rows)
            verified.append(vals)
    data = []
    print("修复档案", len(verified), "隔离异常时间", len(events), flush=True)
    files = {}
    for k in CASES:
        points, (name, sha) = map_year(*k)
        data.extend(points)
        files[name] = sha
    for title, cols, table in [
        ("excluded", "现货 时段 首端 末端 每秒单位 与时段终点之差 成交量", events),
        ("cleaned", "现货 时段 原档案摘要 筛查文件 新摘要 可用行", verified),
        ("coverage", "年 递补 期间 合约 现货 活跃 可用 价格异常", data),
    ]:
        f = DEST / (title + ".csv")
        write_csv(f, cols.split(), sorted(table))
        files[f.name] = digest(f)
    normal = [q for q in data if q[1] == 0]
    total = sum(q[5] for q in normal)
    ok = sum(q[6] for q in normal)
    print("现货小时", ok, total, ok / total, "异常", sum(q[7] for q in normal))
    frozen(
        DEST / "proof.json",
        dict(program=digest(Path(__file__)), archive=FINGERPRINT, active=total, observed=ok, files=files),
    )


if __name__ == "__main__":
    main()
