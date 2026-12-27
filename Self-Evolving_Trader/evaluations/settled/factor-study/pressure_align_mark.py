from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from pressure_mark_archives import DIR, check, path, decode, KEY
from pressure_audit import tab
from pressure_prepared import load_cache

OUT = DIR / "ordered"
DATA = {}
INDEX = {}
ADDITIONAL = {}


def ingest():
    check()
    claim = read(DIR / "sources.json")
    assert claim["code"] == digest(Path(__file__).with_name("pressure_mark_archives.py"))
    assert claim["plan"] == KEY and claim["table"] == digest(DIR / "collect.csv")
    records = tab(DIR / "collect.csv")
    for r in records.itertuples():
        assert r.核对 in ("核验", "无档案")
        INDEX[r.合约, r.时段] = r.摘要 if r.核对 == "核验" else None
    assert len(INDEX) == len(records)
    folder = DIR / "restored"
    evidence = read(folder / "proof.json")
    assert evidence["program"] == digest(Path(__file__).with_name("pressure_mark_restore.py"))
    assert evidence["plan"] == KEY and evidence["original"] == digest(DIR / "sources.json")
    for filename, info in evidence["archives"].items():
        assert all(digest(folder / segment) == expected for segment, expected in info["parts"].items())
        assert digest(folder / filename) == info["digest"]
        ADDITIONAL[filename] = np.load(folder / filename, allow_pickle=False)
    for key, values in load_cache().items():
        DATA[key] = values[0]


def batch(job):
    y, o, m = job
    view = DATA[y, o]
    a, b = view.spans[m]
    month = utc(view.clock[a])[:7]
    span = np.arange(view.clock[a], view.clock[b - 1] + 3600, 60)
    expected = np.repeat(view.hour[a:b, :, 5] > 0, 60, axis=0)
    times = [utc(stamp)[:10] for stamp in view.clock[a:b:24]] if month == "2026-12" else [month]
    raw = np.full((len(span), 20, 4), np.nan)
    results = []
    missing = []
    for col, sym in enumerate(view.symbols[a]):
        for period in times:
            marker = INDEX[sym, period]
            if marker is None:
                content = ADDITIONAL[f"{sym}-{period}.npy"]
            else:
                source = path(sym, period)
                assert digest(source) == marker
                content = decode(source, period)
            chosen = content[(content[:, 0] >= span[0]) & (content[:, 0] <= span[-1])]
            ix = np.searchsorted(span, chosen[:, 0])
            np.testing.assert_array_equal(span[ix], chosen[:, 0])
            assert np.isnan(raw[ix, col]).all()
            raw[ix, col] = chosen[:, 1:]
        good = np.isfinite(raw[:, col, 3])
        valid = good & expected[:, col]
        absent = ~good & expected[:, col]
        closed = np.flatnonzero(valid[59::60])
        if len(closed):
            gap = abs(np.log(raw[59::60, col, 3][closed] / view.hour[a:b, col, 1][closed]))
            worst = float(gap.max())
            mark = int(view.clock[a + closed[gap.argmax()]])
        else:
            worst = None
            mark = None
        results.append(
            [
                *job,
                month,
                str(sym),
                int(expected[:, col].sum()),
                int(valid.sum()),
                int(absent.sum()),
                int((good & ~expected[:, col]).sum()),
                worst,
                mark,
            ]
        )
        if absent.any():
            for day in np.unique((span[absent] // 86400) * 86400):
                mask = absent & (span >= day) & (span < day + 86400)
                missing.append(
                    [*job, str(sym), utc(day)[:10], int(mask.sum()), int(span[mask][0]), int(span[mask][-1])]
                )
    filename = OUT / f"{y}-{o}-{m}.npy"
    np.save(filename, raw.reshape(b - a, 60, 20, 4), allow_pickle=False)
    return filename.name, digest(filename), results, missing


def main(n):
    started = time.time()
    ingest()
    OUT.mkdir(exist_ok=True, parents=True)
    catalog = {}
    intervals = []
    skipped = []
    jobs = [(*key, i) for key in DATA for i in range(12)]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for future in as_completed([pool.submit(batch, k) for k in jobs]):
            name, ref, scope, gaps = future.result()
            catalog[name] = ref
            intervals.extend(scope)
            skipped.extend(gaps)
            if len(catalog) % 12 == 0:
                print(len(catalog), len(skipped), time.time() - started, flush=True)
    for label, names, items in [
        (
            "intervals",
            "年 递补 序号 月份 合约 应有分钟 有效分钟 缺少分钟 非交易分钟 最高对数价差 价差时刻",
            intervals,
        ),
        ("missing", "年 递补 序号 合约 日期 缺少分钟 第一次 最后一次", skipped),
    ]:
        f = OUT / (label + ".csv")
        write_csv(f, names.split(), sorted(items))
        catalog[f.name] = digest(f)
    frozen(
        OUT / "proof.json",
        dict(
            source=digest(Path(__file__)),
            archives=digest(DIR / "sources.json"),
            supplement=digest(DIR / "restored/proof.json"),
            config=KEY,
            files=catalog,
            seconds=time.time() - started,
        ),
    )
    print(
        "应有",
        sum(q[5] for q in intervals),
        "实际",
        sum(q[6] for q in intervals),
        "缺少",
        sum(q[7] for q in intervals),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
