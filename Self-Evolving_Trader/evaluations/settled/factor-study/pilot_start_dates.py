from __future__ import annotations
import time
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from pilot_margin import setup, SPEC as BASE, DEST as ARCHIVE
from pilot_capped import ORDER, SPOT, settings
from pilot_leverage_engine import run
from pressure_prepared import view_at
from pressure_shock_orders import FEED, WEIGHTS, PRICES, STORAGE
from pressure_audit import tab, HOME
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read

DEST = HOME / "start-amount-120"
PLAN = DEST.with_suffix(".json")
KEY = "ab1a2800f3c28cf51ecd506b1c763985f19c7e4696430d0b1171c2bcd7d71bbe"
SPEC = read(PLAN)["design"]
EXACT = {}
DATA = {}


def initialize():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    setup()
    cert = read(ARCHIVE / "proof.json")
    assert digest(ARCHIVE / "profiles.csv") == cert["files"]["profiles.csv"]
    for r in tab(ARCHIVE / "profiles.csv").itertuples():
        if r.日损倍数 == 1:
            EXACT[r.名义倍数, r.逐仓倍数, r.进场分钟, r.高费用, r.退出等待, r.递补] = (
                r.净收益,
                r.回撤,
                r.最大日损,
                r.开仓,
                r.额度限制,
                r.最低剩余比例,
            )
    for k in STORAGE:
        DATA[k] = view_at(k, 0.0068 if k[0] == 2022 else 0.0)


def portion(key, begin, end):
    src = DATA[key]
    a, b = src.spans[begin, 0], src.spans[end - 1, 1]
    spans = np.clip(src.spans - a, 0, b - a)
    assert spans.shape == (12, 2) and sum(y - x for x, y in spans) == b - a
    s = slice(a, b)
    return (
        src.clock[s],
        spans,
        src.lot,
        src.hour[s],
        FEED[key][s],
        PRICES[key][s],
        WEIGHTS[key[0], key[1], 56][52][s],
        STORAGE[key][4][8][s],
        SPOT[key][s],
        ORDER[key],
    )


def spans_of(year, start, variant, entire):
    if entire:
        return [(y, variant if y == 2026 else 0, 0, 12) for y in range(2023, 2027)]
    rows = [(year, 0, start, 12)]
    if start:
        rows.append((year + 1, 0, 0, start))
    return rows


def path(job, case):
    mult, margin, delay, cost, exit_delay = job
    year, month, variant, entire = case
    header = [*job, year, month + 1, variant, entire]
    options = settings((2, 24, delay, cost, exit_delay))
    options[7] = SPEC["限额"]
    state = (float(SPEC["现金"]), -1, float(SPEC["现金"]), False)
    values = [np.array([state[0]])]
    daily = 0.0
    additions = np.zeros(8)
    levels = np.zeros(20)
    levels[0] = 100.0
    levels[10:15] = BASE["缓冲"]
    first, last = 0, 0
    for y, o, start, until in spans_of(year, month, variant, entire):
        frame = portion((y, o), start, until)
        clock = frame[0]
        if not first:
            first = int(clock[0])
        if last:
            assert int(clock[0]) == last
        last = int(clock[-1]) + 3600
        status, t, final, result, account, nav, stats, _ = run(
            *frame, options, *state, False, margin, mult, levels, True
        )
        if status:
            return None, [*header, int(clock[t]), status, final], None
        np.testing.assert_allclose(result.sum(1), account[:, 1] - account[:, 0], atol=1.0e-6, rtol=0.0)
        assert (
            abs(final - state[0] - result.sum()) < 1.0e-6 and np.nanmin(nav) > 0.0 and account[-1, 12] == 0.0
        )
        assert abs(final - account[-1, 13]) < 1.0e-6
        values.append(nav)
        daily = max(daily, np.max(account[:, 9]))
        additions += np.array(
            [
                stats[16],
                stats[4],
                stats[6],
                account[:, 7].sum(),
                account[:, 2].sum(),
                account[:, 3].sum(),
                account[:, 11].sum(),
                stats[10],
            ]
        )
        state = (final, int(account[-1, 14]), account[-1, 15], bool(account[-1, 10]))
    total = np.concatenate(values)
    hours = (last - first) // 3600
    assert hours * 60 + 1 == len(total)
    assert hours == 34896 if entire else hours in (8760, 8784)
    net = total[-1] - total[0]
    dd = 100.0 * np.nanmax(1.0 - total / np.fmax.accumulate(total))
    loss = 100.0 * np.nanmin(total[1440:] / total[:-1440] - 1.0)
    positive = int(np.sum(np.diff(total[::1440]) > 0.0))
    trough = np.nanmin(total)
    check = None
    if entire:
        prior = EXACT[(*job, variant)]
        diff = np.subtract([net, dd, daily, additions[3], additions[1], levels[0]], prior)
        assert np.max(abs(diff)) < 1.0e-6
        check = [*job, variant, *diff]
    return (
        [
            *header,
            first,
            last,
            hours,
            net,
            net / hours,
            dd,
            trough,
            daily,
            loss,
            positive,
            *additions,
            levels[8],
            levels[9],
            levels[0],
            int(levels[6]),
            levels[5],
            *levels[15:],
        ],
        None,
        check,
    )


def batch(job):
    cases = [
        (2022, 0, 0, 0),
        *((y, m, 0, 0) for y in range(2023, 2026) for m in range(12)),
        (2023, 0, 0, 1),
        (2023, 0, 1, 1),
    ]
    return [path(job, case) for case in cases]


def main(n):
    t = time.monotonic()
    initialize()
    jobs = [(size, margin, *env) for size in SPEC["名义"] for margin in SPEC["逐仓"] for env in SPEC["环境"]]
    path(jobs[0], (2023, 0, 0, 1))
    completed = {}
    print("基准校对成功", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(batch, job): job for job in jobs}
        for f in as_completed(pending):
            completed[pending[f]] = f.result()
            if len(completed) % 6 == 0:
                print("进度", len(completed), time.monotonic() - t, flush=True)
    data, bad, checks = ([r[j] for key in jobs for r in completed[key] if r[j] is not None] for j in range(3))
    base = "名义倍数 逐仓倍数 进场分钟 高费用 退出等待 "
    group = base + "年 月 递补 四年 "
    result = (
        group
        + "开始 结束 小时 净收益 每小时 回撤 最低权益 最大日损 最差滚动日 盈利日 停机 额度限制 缺失分钟 开仓 手续费 资金费 持仓分钟 止损 最高实际倍数 最高占用 最低剩余比例 首次风险 缺失标记 压力005 压力010 压力025 压力050 压力100"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, names, rows in [
        ("paths", result, data),
        ("failed", group + "时间 类型 权益", bad),
        ("checks", base + "递补 净收益差 回撤差 日损差 开仓差 限制差 最低剩余比例差", checks),
    ]:
        assert all(len(r) == len(names.split()) for r in rows)
        f = DEST / (label + ".csv")
        write_csv(f, names.split(), rows)
        files[f.name] = digest(f)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, source=digest(Path(__file__)), files=files, duration=time.monotonic() - t),
    )
    print("开户日期敏感性", len(data), len(bad), len(checks), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
