from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc
from pressure_audit import HOME, CASES, tab
from pressure_prepared import STORAGE
from pressure_deadline_select import setup, playback, DEST as BASE
from pressure_turnover_tilt import price_history

KEY = "425fa3624f359adacf4d8b32044242260e4a20584272d23dbbd8acb829c17625"
PLAN = HOME / "monthly-selection-74.json"
STUDY = read(PLAN)["design"]
DEST = HOME / "monthly-selection-74"
INPUT = HOME / "exit-grid-71"
TRAJECTORIES = {}
SELECTION = {}
STATES = {}
BEFORE = {}
TRUTH = {}


def observation(src, a, prices):
    log = np.log(prices[:959])
    assert len(log) == 959
    btc = list(src.symbols[a]).index("BTCUSDT")
    previous = log[-1] - log[-169]
    weekly = np.diff(log[-169:], axis=0)
    features = np.array(
        [
            previous[btc],
            log[-1, btc] - log[-673, btc],
            previous.mean(),
            np.mean(previous > 0.0),
            np.std(previous),
            np.mean(np.std(weekly, axis=0)),
        ]
    )
    assert np.isfinite(features).all()
    return features


def read_archive():
    proof = read(INPUT / "proof.json")
    assert proof["program"] == digest(Path(__file__).with_name("pressure_close_stress.py"))
    assert digest(INPUT / "observations.npz") == proof["files"]["observations.npz"]
    with np.load(INPUT / "observations.npz", allow_pickle=False) as z:
        params = pd.DataFrame(z["keys"], columns=proof["columns"])
        outcomes = pd.DataFrame(z["metrics"][:, proof["methods"].index(23)], columns=proof["metrics"])
    a = pd.concat([params, outcomes], axis=1)
    assert (a.状态 == 0).all() and len(a) == 55296
    a["gain"] = a.净收益 / a.小时 / a.本金 * 10000.0
    chosen = a[a.本金.isin(STUDY["初始"]) & a.规则.isin(STUDY["候选"])]
    v = chosen.groupby(["年", "递补", "月", "规则", "本金", "高成本", "参与率"]).gain.mean()
    for k, g in v.groupby(level=[0, 1, 2]):
        means = g.droplevel([0, 1, 2]).groupby(level=[0, 1]).mean().unstack()
        mat = means.loc[STUDY["候选"], STUDY["初始"]].to_numpy()
        assert mat.shape == (5, 3) and np.isfinite(mat).all()
        key = tuple(map(int, k))
        TRAJECTORIES[key] = mat - mat[:1]
    for y, o in [(2022, 0), *CASES]:
        src = STORAGE[y, o][0]
        for i, ((left, right), (closes, _)) in enumerate(
            zip(src.spans, price_history((y, o), src), strict=True), start=1
        ):
            key = y, o, i
            start = int(src.clock[left])
            end = int(src.clock[right - 1]) + 3600
            assert start % 86400 == 0 and utc(start)[:7] == f"{y}-{i:02d}"
            STATES[key] = observation(src, left, closes)
            BEFORE[key] = start, end
    assert set(BEFORE) == set(TRAJECTORIES) and len(STATES) == 72


def ranked(ident, method, allowed):
    y, o, m = ident
    target = BEFORE[ident][0]
    _, kind, count, policy = STUDY["策略"][method]
    if not kind:
        return count, [], 0.0, 0
    old = sorted(
        [k for k in allowed if BEFORE[k][1] <= target - 86400 and (k[0] < 2026 or k[1] == o)],
        key=lambda k: BEFORE[k][1],
    )
    assert all(BEFORE[k][1] <= target - 86400 for k in old)
    if len(old) < STUDY["历史最小"]:
        return 9, [], 0.0, 0
    matrix = np.vstack([STATES[k] for k in old])
    sd = np.maximum(matrix.std(0), 1.0e-6)
    separation = np.sum(((matrix - STATES[ident]) / sd) ** 2, axis=1)
    back = np.arange(len(old) - 1, -1, -1)
    weight = np.ones(len(old))
    if kind == 1:
        ranking = separation
    elif kind == 4:
        ranking = separation + back / 6.0
    else:
        ranking = back
    if kind == 3:
        weight = np.exp2(-back / count)
    best = np.argsort(ranking, kind="stable")
    use = best[:count] if count and kind != 3 else best
    chosen = [old[i] for i in use]
    values = np.stack([TRAJECTORIES[k] for k in chosen])
    if policy == 3:
        terms = values[:, :, -1]
    elif policy == 4:
        terms = values[:, :, 0]
    else:
        terms = values.mean(2)
    scores = np.average(terms, weights=weight[use], axis=0)
    if policy == 1:
        scores = np.where((terms > 0).sum(0) > len(terms) / 2, scores, 0.0)
    if policy == 2:
        scores -= terms.std(0, ddof=1) / np.sqrt(len(terms))
    winner = np.argmax(scores)
    selected = STUDY["候选"][winner] if scores[winner] > STUDY["下限"] else 9
    return selected, chosen, float(scores[winner]), max(BEFORE[q][1] for q in chosen)


def commit():
    evidence = []
    for k in sorted(STATES):
        y, o, m = k
        if y == 2022:
            continue
        for i in range(len(STUDY["策略"])):
            decision = ranked(k, i, STATES)
            trimmed = {j for j in STATES if BEFORE[j][0] < BEFORE[k][0]}
            assert ranked(k, i, trimmed) == decision
            assignment, matches, score, last = decision
            SELECTION[(*k, i)] = assignment
            issue = BEFORE[k][0]
            cohort = ",".join(f"{year}-{month:02d}-{alt}" for year, alt, month in matches)
            evidence.append([*k, i, issue - 3600, last, assignment, score, len(matches), cohort, *STATES[k]])
    path = DEST / "decisions.csv"
    write_csv(
        path,
        "年 递补 月 方案 信息截止 最近成熟 选择 得分 相似月数 候选月份 BTC周 BTC四周 市场周 上涨比例 分散度 波动".split(),
        evidence,
    )
    frozen(
        DEST / "decisions.json",
        dict(plan=KEY, code=digest(Path(__file__)), actions=digest(path), count=len(evidence)),
    )
    return path


def run(job):
    method, phase, delay, invest, part, tier = job
    rows = []
    failures = []
    capital = 10000.0
    snapshot = None
    chunks = []
    records = []
    controls = []
    days = []
    for y, o in CASES:
        if o:
            capital = snapshot
        elif y == 2026:
            snapshot = capital
        beginning = capital
        annual = []
        payment = 0.0
        traded = 0.0
        for month in range(1, 13):
            code = SELECTION[y, o, month, method]
            active = phase if code in (9, 25, 43) else 0
            prefix = [*job, y, o, month, code, active]
            if capital is None:
                failures.append([*prefix, 4, 0, "上一时段未完成"])
                continue
            ident = 56, code, active, delay, invest, y, o
            src, output = playback(ident, month - 1, capital, part, tier, 23, False)
            status, t, j, net, exposure, coins, stats, _ = output
            if status:
                failures.append(
                    [*prefix, status, int(src.clock[t]), src.symbols[t, j] if j >= 0 else "总权益"]
                )
                capital = None
                continue
            end = capital + net.sum()
            assert abs(net.sum() - coins.sum()) < 1.0e-5
            rows.append(
                [
                    *prefix,
                    capital,
                    end,
                    len(net),
                    net.mean(),
                    stats[1],
                    stats[2],
                    stats[0],
                    stats[3],
                    exposure.mean(),
                ]
            )
            annual.append(net)
            capital = end
            payment += stats[2]
            traded += stats[1]
        if len(annual) != 12:
            continue
        current = np.concatenate(annual)
        if method < 5 and part == 0.01 and not tier:
            record = TRUTH[code, active, delay, invest, y, o]
            gap = abs(np.subtract([beginning, capital, traded, payment], record))
            if np.max(gap) >= 1.0e-5:
                raise ValueError((job, y, o, list(gap)))
            controls.append([*job, y, o, *gap])
        if y < 2026:
            chunks.append(current)
            continue
        if len(chunks) != 3:
            continue
        history = np.concatenate([*chunks, current])
        assert len(history) == 34896 and abs(1.0e4 + history.sum() - capital) < 1.0e-5
        day = history.reshape(-1, 24).sum(1)
        nav = 10000.0 + np.r_[0.0, history.cumsum()]
        dd = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
        worst = 100 * np.min(history / nav[:-1])
        min_day = 100.0 * np.min(day / nav[:-1:24])
        compound = 10000.0 * np.log(nav[-1] / 1.0e4) / len(history)
        records.append([*job, o, history.sum(), history.mean(), dd, worst, min_day, compound])
        days.append(day)
    return rows, failures, records, controls, days


def main(n):
    start = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    DEST.mkdir(exist_ok=True, parents=True)
    read_archive()
    notes = commit()
    assert digest(BASE / "annual.csv") == read(BASE / "proof.json")["files"]["annual.csv"]
    known = tab(BASE / "annual.csv")
    for r in known[(known.方法 == 23) & (known.年 != 2022)].itertuples():
        TRUTH[r.方案, r.相位, r.延迟, r.复投, r.年, r.递补] = (r.期初, r.期末, r.执行支出, r.资金费)
    jobs = [
        (i, p, d, invest, f, c)
        for i in range(len(STUDY["策略"]))
        for p in range(2)
        for d in [180, 600]
        for invest in [0, 1]
        for f in STUDY["参与率"]
        for c in range(2)
    ]
    outcomes = {jobs[0]: run(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(run, j): j for j in jobs[1:]}
        for future in as_completed(tasks):
            outcomes[tasks[future]] = future.result()
            if len(outcomes) % 96 == 0:
                print(len(outcomes), time.time() - start, flush=True)
    months, failures, overall, checks, daily = (
        [row for j in jobs for row in outcomes[j][i]] for i in range(5)
    )
    assert len(checks) == 200 and len(months) + len(failures) == len(jobs) * 60 and len(daily) == len(overall)
    head = "方法 相位 延迟 复投 参与率 高成本 "
    calendar = head + "年 递补 月 选择 实际相位 "
    data = {notes.name: digest(notes)}
    for name, header, values in [
        ("months", calendar + "起始 期末 小时 每小时 执行支出 资金费 成交额 成交数 平均持仓", months),
        ("invalid", calendar + "状态 时刻 原因", failures),
        ("paths", head + "递补 净收益 每小时 回撤 最差小时 最差日 几何基点", overall),
        ("checks", head + "年 递补 期初差 期末差 执行差 资金费差", checks),
    ]:
        names = header.split()
        assert all(len(r) == len(names) for r in values)
        file = DEST / (name + ".csv")
        write_csv(file, names, values)
        data[file.name] = digest(file)
    file = DEST / "daily.npz"
    np.savez_compressed(file, days=np.stack(daily))
    data[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            code=digest(Path(__file__)),
            tables=data,
            decision=digest(DEST / "decisions.json"),
            elapsed=time.time() - start,
        ),
    )
    print("时序核对", len(months), len(failures), len(overall), len(checks), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
