from __future__ import annotations
import time
from pathlib import Path
import sys
import math
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from sim.position_signals import standardized
from sim.position_overlay import distribute
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from pressure_prepared import STORAGE, load_cache
from pressure_turnover_tilt import measure, WEIGHTS, STUDY, observations
from pressure_audit import HOME, tab
from pressure_bounded_engine import FailedFill

PLAN = HOME / "permutation-58.json"
KEY = "3e228f0ea5ecbdb8d14ab14168282db0758ec370964c6f69f099af65d351bab2"
PRIOR = HOME / "turnover-57"
SPEC = read(PLAN)["design"]
OUTPUT = HOME / "permutation-58"
DATA = {}
REF = {}
FILTERS = SPEC["措施"]
YEARS = (2023, 2024, 2025, 2026)


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    STORAGE.update(load_cache())
    for y in YEARS:
        src = STORAGE[y, 0][0]
        ratio = observations((y, 0), src)[:, :, 0]
        active = np.isfinite(ratio)
        score = np.clip(standardized(np.where((active.sum(1) >= 16)[:, None], -ratio, np.nan)), -2.0, 2.0)
        DATA[y] = src.spans, active, score
    old = read(PRIOR / "proof.json")
    assert digest(PRIOR / "paths.csv") == old["files"]["paths.csv"]
    base = tab(PRIOR / "paths.csv")
    good = base[(base.参与率 == 0.01) & (base.高成本 == 0) & (base.递补 == 0) & base.措施.isin([0, *FILTERS])]
    for r in good.itertuples():
        REF[r.方案, r.措施, r.相位, r.延迟, r.复投] = r.每小时, r.最大回撤, r.增长基点
    assert len(REF) == 112


def draw(seed):
    rng = np.random.default_rng(SPEC["种子"] + seed)
    weights = {}
    for y in YEARS:
        groups, good, defined = DATA[y]
        rank = np.empty_like(defined)
        eligible = good.copy()
        for a, b in groups:
            perm = np.arange(20) if seed == 0 else rng.permutation(20)
            rank[a:b] = defined[a:b, perm]
            eligible[a:b] &= good[a:b, perm]
        eligible &= eligible.sum(axis=1, keepdims=True) >= 16
        weights[y] = rank, eligible
    return weights


def align(table, model, rule):
    _, sign, value, *_ = STUDY["选项"][rule]
    assert (sign == -1 and value > 0.0) or rule == 0
    for y in YEARS:
        original = STORAGE[y, 0][1][model]
        if rule == 0:
            WEIGHTS[y, 0, model] = [original]
            continue
        rank, usable = table[y]
        subset = usable & (original < 0.0)
        base = np.where(subset, -original, 0.0)
        budget = base.sum(1, keepdims=True)
        tilt = distribute(base * np.exp(rank * value), budget, 0.25)
        chosen = np.where(subset.sum(1, keepdims=True) <= 1, base, tilt)
        assert np.max(np.abs(chosen.sum(1, keepdims=True) - budget)) < 1.0e-8
        target = np.where(subset, -chosen, original)
        assert np.array_equal(target[original >= 0], original[original >= 0])
        WEIGHTS[y, 0, model] = [target]


def path(model, phase, delay, invest):
    opening = 10000.0
    peak = opening
    risk = 0.0
    total_cost = 0.0
    worst_day = 0.0
    turn = 0.0
    for y in YEARS:
        item = (model, phase, delay, invest, 0.01, 0, 0)
        stats, net, _, _, _ = measure(item, y, 0, 0.0, opening, False)
        end = opening + net.sum()
        nav = opening + np.r_[0.0, net.cumsum()]
        ceiling = np.maximum(peak, np.maximum.accumulate(nav))
        risk = max(risk, np.max(1.0 - nav / ceiling))
        peak = ceiling[-1]
        day = net.reshape(-1, 24).sum(1)
        worst_day = min(worst_day, float(100.0 * np.min(day / nav[:-1:24])))
        total_cost += stats[7]
        turn += stats[6]
        opening = end
    return (
        (opening - 10000.0) / 34896.0,
        risk * 100.0,
        math.log(opening / 10000.0) * 10000.0 / 34896.0,
        total_cost / 34896.0,
        turn / 34896.0,
        worst_day,
    )


def assess(seed):
    info = draw(seed)
    rows = []
    failures = []
    errors = []
    for model in SPEC["模型"]:
        for rule in [0, *FILTERS] if seed == 0 else FILTERS:
            align(info, model, rule)
            for invest in (0, 1):
                for phase in (0, 1):
                    for delay in (180, 600):
                        stamp = [seed, model, rule, invest, phase, delay]
                        try:
                            values = path(model, phase, delay, invest)
                        except FailedFill as exc:
                            if not seed:
                                raise
                            failures.append([*stamp, str(exc)])
                            continue
                        if seed == 0:
                            ref = REF[model, rule, phase, delay, invest]
                            delta = np.abs(np.subtract(values[:3], ref))
                            assert delta.max() < 1.0e-7, (stamp, values[:3], ref)
                            errors.append([*stamp, *delta])
                        rows.append([*stamp, *values])
    return rows, failures, errors


def main(n):
    started = time.time()
    setup()
    groups = {0: assess(0)}
    print("初值核对", len(groups[0][2]), time.time() - started, flush=True)
    seeds = range(1, SPEC["次数"] + 1)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        submitted = {pool.submit(assess, k): k for k in seeds}
        for task in as_completed(submitted):
            groups[submitted[task]] = task.result()
            if (len(groups) - 1) % 24 == 0:
                print(len(groups) - 1, time.time() - started, flush=True)
    records, problems, tests = ([entry for k in sorted(groups) for entry in groups[k][i]] for i in range(3))
    assert len(tests) == 112 and len(records) + len(problems) == len(seeds) * 96 + 112
    fields = "组号 方案 强度 复投 相位 延迟 "
    OUTPUT.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for group, more, rows in [
        ("paths", "每小时 最大回撤 增长基点 交易成本 每小时成交额 最差日", records),
        ("checks", "净收益差 回撤差 增长基点差", tests),
        ("invalid", "原因", problems),
    ]:
        file = OUTPUT / (group + ".csv")
        cols = (fields + more).split()
        assert all(len(row) == len(cols) for row in rows)
        write_csv(file, cols, rows)
        hashes[file.name] = digest(file)
    frozen(
        OUTPUT / "proof.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            tables=hashes,
            count=len(records),
            misses=len(problems),
            seconds=time.time() - started,
        ),
    )
    print("核对", len(records), len(problems), len(tests), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
