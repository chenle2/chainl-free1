from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from pressure_shock_orders import setup, run, SPEC as SETTINGS, DEST as REFERENCE, STORAGE, SIGNAL
from pressure_recovery_profile import DEST as RECOVERY
from pressure_audit import HOME, tab

PLAN = HOME / "shock-balance-89.json"
KEY = "6e994e0884b8980b1bc0f79760bcd7165ca260b1f630fa5c5126e75a22323590"
SPEC = read(PLAN)["design"]
DEST = PLAN.with_suffix("")
HEADERS = {}
INDICES = {}
BEFORE = {}


def normalize():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    ref = read(REFERENCE / "proof.json")
    base = read(RECOVERY / "proof.json")
    assert all(digest(RECOVERY / f) == v for f, v in base["files"].items())
    assert all(digest(REFERENCE / f) == v for f, v in ref["files"].items())
    assert base["source"] == digest(REFERENCE / "proof.json")
    setup()
    for name in ("performance", "months", "events", "trace", "contracts", "invalid"):
        data = tab(REFERENCE / (name + ".csv"))
        HEADERS[name] = list(data.columns)
        if name == "performance":
            for r in data.itertuples(index=False):
                if r.行动 not in SPEC["执行方案"]:
                    continue
                BEFORE[tuple(r[:7])] = np.array([r.期末, r.回撤, r.最差小时, r.最差日, r.执行支出, r.资金费])
    events = tab(RECOVERY / "signals.csv")
    assert set(events.规则) == set(SPEC["确认组"])
    for ident, values in events.groupby(["规则", "年", "递补"]):
        code, y, o = ident
        span = STORAGE[y, o][0].spans
        rows = values.行.to_numpy(dtype=int)
        month = values.月.to_numpy(dtype=int) - 1
        slot = span[month, 0] * 60 + rows
        asset = values.合约序号.to_numpy(dtype=int)
        level = values.等级.to_numpy(dtype=int)
        assert (slot < span[month, 1] * 60).all() and (rows >= 0).all()
        assert np.all((level >= 2) & (level <= 4))
        INDICES[code, y, o] = slot, asset, level
    for (y, o), trigger in SIGNAL.items():
        ref = trigger[:, :2].any(1)
        expected = np.where(ref[:, None] & (trigger[:, 2:] >= 2), trigger[:, 2:], 0)
        slots, col, values = INDICES[0, y, o]
        rebuilt = np.zeros_like(expected)
        rebuilt[slots, col] = values
        np.testing.assert_array_equal(expected, rebuilt)
    print("核对", len(BEFORE), len(events), flush=True)


def select(code):
    for (y, o), trigger in SIGNAL.items():
        current = np.zeros_like(trigger)
        if (code, y, o) in INDICES:
            slot, asset, strength = INDICES[code, y, o]
            current[slot, 0] = 1
            current[slot, asset + 2] = strength
        SIGNAL[y, o] = current


def compare(job):
    code, amount, lag, method, wait = job
    select(code)
    records = run((amount, lag, method, wait))
    completed = []
    logs = []
    for overview, months, events, traces, coins, failure in records:
        if overview is not None:
            base = BEFORE[tuple(overview[:7])]
            idx = [
                HEADERS["performance"].index(k)
                for k in ["期末", "回撤", "最差小时", "最差日", "执行支出", "资金费"]
            ]
            error = np.array([overview[j] for j in idx]) - base
            if code == 0:
                np.testing.assert_allclose(error, 0.0, atol=1.0e-6, rtol=0.0)
                logs.append([*overview[:7], *error])
            overview = [code, *overview, error[0]]
        results = [overview]
        for values in [months, events, traces, coins]:
            results.append([[code, *v] for v in values])
        results.append(None if failure is None else [code, *failure])
        completed.append(results)
    return completed, logs


def main(n):
    assert 1 <= n <= 36
    start = time.time()
    normalize()
    tasks = [
        (code, amount, delay, method, wait)
        for code in SPEC["确认组"]
        for amount in SETTINGS["仓位上限"]
        for delay in SETTINGS["常规延迟"]
        for method in SPEC["执行方案"]
        for wait in SPEC["保护等待"]
    ]
    assert len(tasks) == 216
    results = {tasks[0]: compare(tasks[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(compare, k): k for k in tasks[1:]}
        for f in as_completed(pending):
            results[pending[f]] = f.result()
            if len(results) % 24 == 0:
                print("成交与减仓核对", len(results), time.time() - start, flush=True)
    groups = [r for k in tasks for r in results[k][0]]
    checks = [r for k in tasks for r in results[k][1]]
    assert len(checks) == len(BEFORE) == 120 and len(groups) == 1080
    files = {}
    DEST.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(("performance", "months", "events", "trace", "contracts", "invalid")):
        if i in (0, 5):
            body = [g[i] for g in groups if g[i] is not None]
        else:
            body = [r for g in groups for r in g[i]]
        columns = ["确认", *HEADERS[name]]
        if i == 0:
            columns.append("较原分批增量")
        file = DEST / (name + ".csv")
        assert all(len(v) == len(columns) for v in body)
        write_csv(file, columns, body)
        files[file.name] = digest(file)
    log = DEST / "checks.csv"
    write_csv(
        log, [*HEADERS["performance"][:7], *"期末差 回撤差 小时差 日差 支出差 资金费差".split()], checks
    )
    files[log.name] = digest(log)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            inputs=digest(RECOVERY / "proof.json"),
            files=files,
            elapsed=time.time() - start,
        ),
    )
    print("确认方案账户", len(groups), len(checks), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
