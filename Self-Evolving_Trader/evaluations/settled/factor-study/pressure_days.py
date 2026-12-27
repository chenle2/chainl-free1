from __future__ import annotations
import sys
from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx
import numpy as np
from pressure_coverage import collect
from pressure_supplement import SOURCE, single, location, decode
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv


def complete(category):
    assert category in ["premium", "index"]
    root = SOURCE / category
    dest = root / "daily-match"
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest / "proof.json").exists()
    data, holes, files = collect(root, category)
    need = {}
    for (s, month), rows in holes.items():
        for row in rows:
            need.setdefault((s, utc(row[-1])[:10]), []).append(row)
    print("日级补录", category, len(need), flush=True)
    records = []
    inputs = {}
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=12.0) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        jobs = {pool.submit(single, client, category, s, d): (s, d) for s, d in need}
        for future in as_completed(jobs):
            key = jobs[future]
            s, d, result, hours, begin, stop, size, ref = future.result()
            accepted = 0
            if result == "核验通过":
                content = location(category, s, d)
                assert digest(content) == ref
                inputs[content.name] = ref
                table = decode(content.read_bytes(), category, d)
                points = {int(row[0]): row[[1, 2, 3, 4, 6, 8]] for row in table}
                for y, o, month, k, j, t in need[key]:
                    if t in points:
                        values = data[y, o][1]
                        assert not np.isfinite(values[month, k, j, 3])
                        values[month, k, j] = points[t]
                        accepted += 1
            records.append([s, d, result, hours, len(need[key]), accepted])
    totals = []
    verified = {}
    for (y, o), (view, values) in data.items():
        for i, (a, b) in enumerate(view.spans):
            current = view.series[i, 958 : 958 + b - a, :, 8] > 0.0
            available = np.isfinite(values[i, 168 : 168 + b - a, :, 3]) & current
            totals.append([int(y), int(o), utc(view.clock[a])[:7], int(current.sum()), int(available.sum())])
        f = dest / f"{y}-{o}.npz"
        np.savez_compressed(
            f, values=values, spans=view.spans, clock=view.clock, symbols=view.symbols[view.spans[:, 0]]
        )
        verified[f.name] = digest(f)
    for name, cols, table in [
        ("joined", "名称 日期 状态 小时 缺失 补回", sorted(records)),
        ("coverage", "年度 递补 期间 交易中 可用", totals),
    ]:
        f = dest / (name + ".csv")
        write_csv(f, cols.split(), table)
        verified[f.name] = digest(f)
    normal = [k for k in totals if not k[1]]
    frozen(
        dest / "proof.json",
        dict(
            program=digest(Path(__file__)),
            prior=digest(root / "aligned.json"),
            data=files,
            inputs=inputs,
            files=verified,
            active=sum(v[3] for v in normal),
            observed=sum(v[4] for v in normal),
        ),
    )
    print(
        "核验",
        category,
        read(dest / "proof.json")["active"],
        read(dest / "proof.json")["observed"],
        len(records),
        sum(x[5] for x in records),
    )
    print([r for r in records if r[4] != r[5]][:5])


if __name__ == "__main__":
    complete(sys.argv[1])
