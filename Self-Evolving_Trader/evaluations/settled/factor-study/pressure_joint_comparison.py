from __future__ import annotations
from pathlib import Path
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from hashlib import sha256

SPECFILE = HOME / "evidence-46.json"
KEY = "3abe1d79f3c2729f308f8bff31097ce5f7d7edf3848488a6c3610bc17ec2d7a2"
SPEC = read(SPECFILE)["design"]
DEST = HOME / "evidence-46"
HISTORY = SPEC["前期"]
CURRENT = SPEC["后期"]
SPECIAL = SPEC["分钟"]
TAGS = HISTORY + CURRENT + SPECIAL
TIME = pd.date_range("2023-01-01", "2026-12-24")
PARAMS = read(HOME / "shared-45.json")["design"]["参数"]
DAYS = {}
BLOCKS = SPEC["日块"]
N = SPEC["抽样"]


def source(tag):
    folder = HOME / tag
    if tag in SPECIAL:
        parts = []
        cash = []
        proof = read(folder / "verified.json")
        for key, h in sorted(proof["groups"].items()):
            item = folder / "accounts" / key
            assert digest(item / "evidence.json") == h
            register = read(item / "evidence.json")
            assert all(digest(item / n) == register["files"][n] for n in ("days.npz", "paths.csv"))
            with np.load(item / "days.npz", allow_pickle=False) as z:
                cash.append(z["data"])
            part = tab(item / "paths.csv")
            assert len(part) == len(cash[-1])
            parts.append(part)
        data = pd.concat(parts, ignore_index=True).rename(
            columns={"回撤": "最大回撤", "日跌幅": "最差日收益率", "小时跌幅": "最差小时收益率"}
        )
        data["仓位上限"] = 10000
        data["费用"] = "压力"
        data["编号"] = data.策略 * 100 + data.动作
        return data, np.vstack(cash)
    meta = read(folder / "evidence.json")
    assert all(digest(folder / name) == h for name, h in meta["tables"].items()), tag
    data = tab(folder / "paths.csv")
    with np.load(folder / "daily.npz", allow_pickle=False) as z:
        matrix = z["days"]
    if tag in HISTORY:
        data["参与率"] = 0.05
    if tag == "participation-27":
        data["参与率"] = data.来自试验.astype(float)
    return data, matrix


def baseline(tag, row):
    if tag in HISTORY:
        return "earlier", row.编号 == 0, False
    if tag == "participation-27":
        return "vol", row.策略 == 0, False
    if tag == "impact-30":
        return "new", row.策略 == 0 and row.退出 == 19, row.策略 == 41 and row.退出 == 19
    return "new", False, False


def ingest(tag):
    table, calendar = source(tag)
    assert calendar.shape == (len(table), 1454), tag
    np.testing.assert_allclose(calendar.mean(1) / 24.0, table.每小时, atol=1.0e-7, rtol=0.0)
    wanted = table[(table.连续 == 1) & (table.递补 == 0) & (table.费用 == "压力") & (table.仓位上限 == 10000)]
    records = []
    short = []
    for ident, item in wanted.groupby(["编号", "参与率", "复投"], sort=True):
        i, part, wealth = ident
        row = item.iloc[0]
        code = int(row.策略)
        count = 6
        if tag == "shared-45" and code >= 4:
            count = PARAMS[code - 4][1]
        family, primary, secondary = baseline(tag, row)
        name = [tag, int(i), code, float(part), int(wealth), family]
        keys = {(p, d) for p in range(count) for d in (180, 600)}
        present = set(zip(item.起点, item.延迟, strict=True))
        assert present.issubset(keys) and len(present) == len(item), name
        if keys != present:
            short.append([*name, len(present), len(keys)])
            continue
        daily = calendar[item.index]
        entry = 10000.0 + np.cumsum(daily, axis=1) - daily
        assert (entry > 0).all()
        log_rate = np.log1p(daily / entry) * 10000.0
        rate = log_rate if wealth else daily
        stats = [
            len(item),
            item.每小时.mean(),
            item.每小时.min(),
            item.最大回撤.max(),
            item.最差日收益率.min(),
            item.最差小时收益率.min(),
            log_rate.mean() / 24.0,
        ]
        records.append((name, stats, rate.mean(0), daily.mean(0), bool(primary), bool(secondary)))
    return tag, records, short


def assemble(workers):
    entries = {}
    rejects = []
    anchors = {}
    with ProcessPoolExecutor(max_workers=min(4, workers), mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(ingest, t) for t in TAGS]):
            key, result, gaps = f.result()
            print(key, len(result), len(gaps), flush=True)
            rejects.extend(gaps)
            entries[key] = result
            for row in result:
                name, stats, nav, cash, main, extra = row
                for title, eligible in [("原策略", main), ("持仓与成交过滤", extra)]:
                    if not eligible:
                        continue
                    code = tuple(name[3:] + [title])
                    if code in anchors:
                        np.testing.assert_allclose(nav, anchors[code][2], atol=1.0e-6, rtol=0.0)
                    else:
                        anchors[code] = row
    unique = {}
    differences = []
    info = []
    unpaired = []
    for tag in TAGS:
        for name, stats, series, cash, _, _ in entries[tag]:
            for title in ("原策略", "持仓与成交过滤") if name[5] == "new" else ("原策略",):
                key = tuple(name[3:] + [title])
                if key not in anchors:
                    unpaired.append([*name, title])
                    continue
                ref, values, basis, money, _, _ = anchors[key]
                delta = series - basis
                gap = cash - money
                signature = sha256(np.rint(delta * 1.0e6).astype(np.int64).tobytes()).hexdigest()
                ident = (name[4], signature)
                if ident not in unique:
                    unique[ident] = len(differences)
                    differences.append(delta)
                place = unique[ident]
                np.testing.assert_allclose(differences[place], delta, atol=1.01e-6, rtol=0.0)
                score = (
                    stats[3] <= values[3] + 1.0e-8
                    and stats[4] >= values[4] - 1.0e-8
                    and stats[5] >= values[5] - 1.0e-8
                )
                years = [delta[TIME.year == y].mean() / 24.0 for y in range(2023, 2027)]
                cash_year = [gap[TIME.year == y].mean() / 24.0 for y in range(2023, 2027)]
                omit = (delta.sum() - np.sort(delta)[-10:].sum()) / 34896.0
                info.append(
                    [
                        place,
                        *name,
                        title,
                        ref[0],
                        ref[1],
                        *stats,
                        values[1],
                        gap.mean() / 24.0,
                        delta.mean() / 24.0,
                        int(score),
                        sum(x > 1.0e-9 for x in years),
                        omit,
                        *years,
                        *cash_year,
                    ]
                )
    return info, np.stack(differences, axis=1), rejects, unpaired


def main(workers):
    start = time.time()
    assert digest(SPECFILE) == KEY and all(digest(Path(k)) == v for k, v in read(SPECFILE)["inputs"].items())
    info, mat, rejects, miss = assemble(workers)
    assert len(mat) == 1454 and np.isfinite(mat).all()
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / "effects.npy"
    np.save(file, mat, allow_pickle=False)
    hashes = {file.name: digest(file)}
    main = "实验 编号 策略 参与率 复投 类别"
    rules = (
        "序号 "
        + main
        + " 基准 参照实验 参照编号 路径数 每小时 最小每小时 最大回撤 最差日百分比 最差小时百分比 增长基点 基准每小时 每小时差 评价增量 三项风险未增加 改善年 去除十日 变化2023 变化2024 变化2025 变化2026 金额2023 金额2024 金额2025 金额2026"
    )
    for stem, labels, values in [
        ("index", rules, info),
        ("invalid", main + " 记录数 应有数", rejects),
        ("unpaired", main + " 基准", miss),
    ]:
        names = labels.split()
        assert all(len(item) == len(names) for item in values)
        f = DEST / (stem + ".csv")
        write_csv(f, names, values)
        hashes[f.name] = digest(f)
    frozen(
        DEST / "basis.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            files=hashes,
            shape=list(mat.shape),
            listed=len(info),
            invalid=len(rejects),
            unmatched=len(miss),
            seconds=time.time() - start,
        ),
    )
    print("合并", mat.shape, len(info), len(rejects), len(miss), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
