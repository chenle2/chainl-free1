from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges
from sim.liquid_panel import load_universe
from sim.volume_prices import MinutePrices
from microstructure.directional_volume import MinuteTrades
from collect_2022 import HOME, START, END, DAY, PLAN, POOLS, check
from checking_tape_2022 import AUDIT
from integrity_2022 import active, equal, month_data, aggregate, valid_rows, RAW_FIELDS
from fit_2022 import FIXED, write_data
from luna_settlement import EVENT, SYMBOL, FOLDER

MARKET = HOME / "execution"
TERMS = "0669d70eeb3e9e2994ad140642cde74ba7893fa024089d45bb3e66494f03aaa4"


def settlement():
    p = FOLDER / "valuation-plan.json"
    assert digest(p) == TERMS
    claim = read(p)
    assert claim["method"]["symbol"] == SYMBOL and claim["method"]["cutoff"] == EVENT
    assert all(digest(FOLDER / k) == v for k, v in claim["evidence"].items())
    assert read(FOLDER / "record.json")["scoped"] == PLAN
    return claim["method"]["prices"]


def verified():
    check()
    settlement()
    proof = read(HOME / "boundary-proof.json")
    assert proof["criteria"] == digest(HOME / "examined.json") and proof["digest"] == digest(
        HOME / "boundaries.csv"
    )
    assert all(digest(Path(k)) == v for k, v in proof["sources"].items())
    tape = read(HOME / "examined.json")
    assert tape["criteria"] == digest(HOME / "trades-evidence.json")
    assert all(digest(HOME / k) == v for k, v in tape["evidence"].items())
    calendar = read(HOME / "comparison.json")
    assert calendar["plan"] == PLAN and calendar["proof"] == digest(HOME / "minute-evidence.json")
    assert calendar["supplement"] == digest(HOME / "missing-proof.json")
    assert all(digest(HOME / k) == v for k, v in calendar["tables"].items())
    rows = pd.read_csv(HOME / "matched.csv")
    days = {(r.合约, r.日期): r.档案摘要 for r in rows.itertuples()}
    assert len(days) == len(rows) == tape["archives"]
    assert all((s, d) in days for d, s in calendar["review"])
    assert int(rows.不一致.sum()) == 0 and (rows.核实跨分钟组 == rows.跨分钟组).all()
    return days


def repair_panel():
    folder = POOLS[2022]
    FIXED.mkdir(exist_ok=True)
    for name in ("pool.json", "bars.json"):
        dst = FIXED / name
        if not dst.exists():
            dst.write_bytes((folder / name).read_bytes())
        assert digest(dst) == digest(folder / name)
    limits = read(folder / "bars.json")
    names = {s: f"s{i}" for i, s in enumerate(sorted(limits))}
    with np.load(folder / "panel.npz", allow_pickle=False) as db:
        data = {k: v.copy() for k, v in db.items()}
    audit = pd.read_csv(HOME / "warmup.csv")
    assert set(audit.来源年.unique()) == {2022} and not audit.duplicated(subset=["合约", "小时"]).any()
    for row in audit.itertuples(index=False, name=None):
        s, d, _ = row[:3]
        j = (timestamp(d) - limits[s]["start"]) // 3600
        assert j >= 0
        px = data[names[s] + "_price"][:, j]
        q = data[names[s] + "_volume"][:, j]
        assert equal(np.r_[px / 1.0e9, q], np.asarray(row[3:9])), (s, d)
        px[:] = np.rint(np.asarray(row[9:13]) * 1.0e9).astype(np.int64)
        q[:] = row[13:15]
    seq = names[SYMBOL]
    stop = (EVENT - limits[SYMBOL]["start"]) // 3600
    final = data[seq + "_price"][3, stop]
    assert np.isclose(final / 1.0e9, read(FOLDER / "time-limit.json")["last_bar"][3], atol=1.0e-10, rtol=0)
    assert np.all(data[seq + "_volume"][:, stop + 1 :] == 0) and np.all(data[seq + "_carry"][stop + 1 :] == 0)
    data[seq + "_price"][:, stop + 1 :] = final
    write_data(FIXED / "panel.npz", data)
    return dict(
        source=digest(folder / "panel.npz"),
        files={k: digest(FIXED / k) for k in ("bars.json", "pool.json", "panel.npz")},
        changed=len(audit),
        terminal=float(final / 1.0e9),
    )


def fill(task):
    month, days, tasks = task
    series = {}
    updates = []
    moments = 0
    signals = 0
    for bundle in tasks:
        s, a, b = bundle
        assert utc(a)[:7] == month
        panel = load_universe(FIXED, [s], a, b).panel
        before = np.column_stack(
            [v[:, 0] for v in (panel.open, panel.high, panel.low, panel.close, panel.volume, panel.buy)]
        )
        minutes, _, _ = month_data(bundle)
        for (coin, date), sha in days.items():
            if coin != s or date[:7] != month:
                continue
            at = timestamp(date)
            if not a <= at < b:
                continue
            f = AUDIT / f"{date}-{s}.npy"
            assert digest(f) == sha and read(f.with_suffix(".json"))["rows"] == sha
            start = (at - a) // 60
            length = (min(at + DAY, b) - at) // 60
            ver = np.load(f, allow_pickle=False)[:length]
            rows = minutes[start : start + length]
            assert rows.shape == ver.shape == (length, 8)
            differs = np.flatnonzero(~equal(rows, ver))
            for j in differs:
                updates.append([s, utc(at + int(j) * 60), *rows[j], *ver[j]])
            rows[:] = ver
        assert valid_rows(minutes).all() and len(minutes) * 60 == b - a
        rebuilt = aggregate(minutes)
        bad = np.flatnonzero(~equal(before, rebuilt))
        if bad.size:
            k = bad[0]
            raise ValueError((s, utc(a + int(k) * 3600), before[k], rebuilt[k], len(bad)))
        series[s] = minutes
        moments += len(minutes)
        signals += len(rebuilt)
    assert len(series) == 20
    file = MARKET / (month + ".npz")
    write_data(file, series)
    print(month, signals, moments, len(updates), flush=True)
    return month, digest(file), moments, signals, updates


@lru_cache(maxsize=12)
def prices(month):
    snapshot = read(HOME / "normalized.json")
    file = MARKET / (month + ".npz")
    assert snapshot["plan"] == PLAN and snapshot["settlement"] == TERMS
    assert month.startswith("2022-") and digest(file) == snapshot["prices"][month]
    names = {}
    with np.load(file, allow_pickle=False) as f:
        for s in f.files:
            raw = f[s]
            names[s] = MinuteTrades(timestamp(month + "-01"), raw[:, :4], raw[:, 4:6], raw[:, 6:])
    assert len(names) == 20
    return MinutePrices(names, 0.05, 15, 42)


def run(workers):
    assert 1 <= workers <= 5
    days = verified()
    facts = repair_panel()
    MARKET.mkdir(exist_ok=True)
    by_date = list(active(2022))
    tasks = [(utc(a)[:7], days, [v for v in by_date if v[1] == a]) for a, b in month_edges(START, END)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        outputs = list(pool.map(fill, tasks))
    n = sum(v[2] for v in outputs)
    hours = sum(v[3] for v in outputs)
    edits = [edit for r in outputs for edit in r[4]]
    assert n == 10484130 and hours == 174736 and len(outputs) == 12
    manifest = HOME / "amended.csv"
    write_csv(manifest, ["合约", "时间", *(p + k for p in ("原始", "逐笔") for k in RAW_FIELDS)], edits)
    invalid = pd.read_csv(HOME / "invalid.csv")
    assert set(zip(invalid.合约, invalid.时间)) <= {tuple(row[:2]) for row in edits}
    frozen(
        HOME / "normalized.json",
        dict(
            plan=PLAN,
            settlement=TERMS,
            raw=digest(HOME / "boundary-proof.json"),
            input=digest(HOME / "comparison.json"),
            code=digest(Path(__file__)),
            panel=facts,
            minutes=n,
            hours=hours,
            prices={v[0]: v[1] for v in outputs},
            updates=len(edits),
            edits=digest(manifest),
        ),
    )
    print("核对完成", n, hours, len(edits), facts["changed"], facts["terminal"], flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
