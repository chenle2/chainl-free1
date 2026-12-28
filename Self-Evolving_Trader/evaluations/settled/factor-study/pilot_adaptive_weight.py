from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pilot_start_dates import initialize, portion, spans_of, BASE, DEST as PRIOR
from pilot_capped import settings
from pilot_leverage_engine import run
from pressure_audit import HOME, tab
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "adaptive-quantity-121"
PLAN = DEST.with_suffix(".json")
KEY = "fa2b0a5ad607f5701b759e45fd4c6e0b1ac24e5d7272e0635ed23a08d415d352"
SPEC = read(PLAN)["design"]
REFERENCE = {}
TARGETS = {}


def fresh():
    return float(SPEC["初始"]), -1, float(SPEC["初始"]), False


def reserves():
    a = np.zeros(20)
    a[0] = 100.0
    a[10:15] = BASE["缓冲"]
    return a


def observe(env, state, period, mult, levels):
    year, alt, month = period
    args = portion((year, alt), month, month + 1)
    conf = settings((2, 24, *env))
    assert conf[7] == SPEC["停机"]
    fail, t, cash, pnl, account, nav, count, _ = run(*args, conf, *state, False, 1, mult, levels, True)
    if fail:
        raise ValueError((period, env, int(args[0][t]), fail, cash))
    assert abs(cash - state[0] - pnl.sum()) < 1.0e-6 and np.nanmin(nav) > 0.0 and account[-1, 12] == 0.0
    assert abs(cash - account[-1, 13]) < 1.0e-6 and abs(nav[-1] - cash) < 1.0e-6
    new = (cash, int(account[-1, 14]), account[-1, 15], bool(account[-1, 10]))
    totals = np.array(
        [
            count[16],
            count[4],
            count[6],
            account[:, 7].sum(),
            account[:, 2].sum(),
            account[:, 3].sum(),
            account[:, 11].sum(),
            count[10],
            account[:, 4].sum(),
            account[:, 5].sum(),
        ]
    )
    return new, nav, totals, float(account[:, 9].max()), int(args[0][0]), int(args[0][-1]) + 3600


def estimate(env):
    out = {}
    for alt in (0, 1):
        completed = []
        for year in range(2022, 2027):
            if year <= 2023:
                state = fresh()
            for m in range(12):
                period = year, alt if year == 2026 else 0, m
                initial = state[0]
                state, nav, _, _, begin, end = observe(env, state, period, 1.0, reserves())
                for length in SPEC["回顾"]:
                    k = env, *period, length
                    if len(completed) < length:
                        stats = 0, 0.0, 0.0, 0
                    else:
                        past = completed[-length:]
                        assert (
                            past[-1][0] == begin
                            and sum(len(row[1]) for row in past) == (begin - past[0][2]) // 60
                        )
                        path = np.r_[
                            0.0,
                            np.concatenate([r[1] for r in past])
                            - (completed[-length - 1][1][-1] if len(completed) > length else 0.0),
                        ]
                        assert np.isfinite(path[-1])
                        stats = (
                            int(past[-1][0]),
                            float(path[-1]),
                            float(np.nanmax(np.fmax.accumulate(path) - path)),
                            int(np.count_nonzero(~np.isfinite(path))),
                        )
                    if k in out:
                        assert out[k] == stats
                    out[k] = stats
                delta = nav - initial
                if completed:
                    delta += completed[-1][1][-1]
                completed.append((end, delta, begin))
    return out


def target(job, period):
    scale, length, gate, env = job
    if length == 0:
        return (scale, 0, 0.0, 0.0, 0)
    until, net, loss, missing = REFERENCE[(env, *period, length)]
    approved = (net > 0.0 and loss <= SPEC["风险"], net > 0.0, net <= 0.0, loss <= SPEC["风险"])[gate]
    return (scale if approved and until and not missing else 1.0, until, net, loss, missing)


def portfolio(job, case):
    scale, length, gate, env = job
    year, start, alt, full = case
    data = [scale, length, gate, *env, year, start + 1, alt, full]
    state = fresh()
    chunks = [np.asarray([state[0]])]
    limits = reserves()
    max_loss = 0.0
    totals = np.zeros(10)
    begin = end = 0
    active = 0
    trace = []
    for y, o, a, b in spans_of(*case):
        for m in range(a, b):
            period = y, o, m
            size, source, profit, drop, gaps = target(job, period)
            before = state[0]
            state, nav, summary, worst, now, next_open = observe(env, state, period, size, limits)
            if not begin:
                begin = now
            assert (not end or now == end) and (not source or source == now)
            end = next_open
            active += int(size > 1.0)
            max_loss = max(max_loss, worst)
            totals += summary
            chunks.append(nav)
            if full or year == 2022:
                trace.append(
                    [
                        *data,
                        y,
                        m + 1,
                        source,
                        now,
                        end,
                        profit,
                        drop,
                        gaps,
                        size,
                        before,
                        state[0],
                        state[0] - before,
                        worst,
                        *summary,
                    ]
                )
    curve = np.concatenate(chunks)
    hours = (end - begin) // 3600
    assert len(curve) == hours * 60 + 1 and hours in (8760, 8784, 34896)
    gain = state[0] - curve[0]
    drawback = 100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve))
    rolling = 100.0 * np.nanmin(curve[1440:] / curve[:-1440] - 1.0)
    delta = None
    if not length:
        ref = TARGETS[(scale, *env, year, start + 1, alt, full)]
        diff = np.subtract([gain, drawback, max_loss, rolling, *totals[:8]], ref)
        assert np.max(abs(diff)) < 1.0e-6
        delta = [*data, *diff]
    row = [
        *data,
        hours,
        gain,
        gain / hours,
        drawback,
        max_loss,
        rolling,
        np.nanmin(curve),
        active,
        *totals,
        limits[8],
        limits[9],
        limits[0],
        limits[5],
        limits[18],
    ]
    return row, trace, delta


def run_all(job):
    cases = [
        (2022, 0, 0, 0),
        *((y, m, 0, 0) for y in range(2023, 2026) for m in range(12)),
        (2023, 0, 0, 1),
        (2023, 0, 1, 1),
    ]
    return [portfolio(job, case) for case in cases]


def main(n):
    t = time.monotonic()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    initialize()
    assert digest(PRIOR / "paths.csv") == read(PRIOR / "proof.json")["files"]["paths.csv"]
    for r in tab(PRIOR / "paths.csv").itertuples():
        if r.逐仓倍数 != 1:
            continue
        TARGETS[r.名义倍数, r.进场分钟, r.高费用, r.退出等待, r.年, r.月, r.递补, r.四年] = (
            r.净收益,
            r.回撤,
            r.最大日损,
            r.最差滚动日,
            r.停机,
            r.额度限制,
            r.缺失分钟,
            r.开仓,
            r.手续费,
            r.资金费,
            r.持仓分钟,
            r.止损,
        )
    envs = list(map(tuple, SPEC["环境"]))
    for env in envs:
        REFERENCE.update(estimate(env))
    rules = [(size, 0, -1) for size in [1.0, *SPEC["上限"]]] + [
        (s, k, g) for s in SPEC["上限"] for k in SPEC["回顾"] for g in range(len(SPEC["状态"]))
    ]
    jobs = [(*rule, env) for rule in rules for env in envs]
    first = portfolio(jobs[0], (2023, 0, 0, 1))
    print("逐月衔接", first[2], len(jobs), time.monotonic() - t, flush=True)
    done = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(run_all, job): job for job in jobs}
        for f in as_completed(active):
            done[active[f]] = f.result()
            if len(done) % 15 == 0:
                print(len(done), time.monotonic() - t, flush=True)
    rows = [r[0] for j in jobs for r in done[j]]
    months = [s for j in jobs for r in done[j] for s in r[1]]
    checks = [r[2] for j in jobs for r in done[j] if r[2] is not None]
    group = "上限 回顾 门槛 进场分钟 高费用 退出等待 年 月 递补 四年 "
    events = "停机 额度限制 缺失分钟 开仓 手续费 资金费 持仓分钟 止损 "
    flow = events + "开仓额 平仓额 "
    names = (
        group
        + "小时 净收益 每小时 回撤 最大日损 最差滚动日 最低权益 放大月数 "
        + flow
        + "最高实际倍数 最高占用 最低剩余比例 缺失标记 压力050"
    )
    monthly = (
        group
        + "当年 当月 依据截止 开始 结束 参考收益 参考回撤 参考缺失 当月倍数 期初 期末 净收益 最大日损 "
        + flow
    )
    audit = group + "净收益差 回撤差 最大日损差 最差日差 " + " ".join(k + "差" for k in events.split())
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for label, cols, table in [
        ("profiles", names, rows),
        ("months", monthly, months),
        ("checks", audit, checks),
    ]:
        assert all(len(r) == len(cols.split()) for r in table)
        file = DEST / (label + ".csv")
        write_csv(file, cols.split(), table)
        files[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, source=digest(Path(__file__)), files=files, duration=time.monotonic() - t),
    )
    print("对照与动态账户", len(rows), len(months), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
