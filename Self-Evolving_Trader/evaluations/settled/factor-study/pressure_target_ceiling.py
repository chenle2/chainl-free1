from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import time
import sys
import numpy as np
from pressure_shock_orders import setup, OLD, ANCHORS, STORAGE, FEED, EVENT, PRICES_FLAT, SIGNAL
from pressure_shock_execution import enact
from pressure_net_orders import WEIGHTS
from pressure_prepared import view_at
from pressure_start_risk import calendar, drawdown, window
from pressure_reset_wealth import reset_span
from sim.position_overlay import distribute
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME

DEST = HOME / "short-limit-91"
SPEC = DEST.with_suffix(".json")
KEY = "be217a58146b3702bff64ba82cc56e5912746f7e20327fc23c6fe1135efa972d"
PLAN = read(SPEC)["design"]


def weights(old, ceiling, variant):
    if variant == 0:
        return old.copy()
    short = np.maximum(-old, 0.0)
    target = short.sum(1, keepdims=True)
    if variant in (1, 2):
        limited = np.minimum(short, ceiling)
    else:
        total = np.minimum(target, ceiling * (short > 0.0).sum(1, keepdims=True))
        limited = distribute(short, total, ceiling)
        np.testing.assert_allclose(limited.sum(1, keepdims=True), total, atol=1.0e-8, rtol=0.0)
    assert limited.max() <= ceiling + 1.0e-8 and np.all(limited >= 0.0)
    if variant in (2, 4):
        factor = np.divide(
            limited.sum(1, keepdims=True), target, out=np.zeros_like(target), where=target > 0.0
        )
        assert factor.max() <= 1.0 + 1.0e-8
        measured = short * factor
        np.testing.assert_allclose(measured.sum(1), limited.sum(1), atol=1.0e-8, rtol=0.0)
        limited = measured
    result = old.copy()
    result[old < 0.0] = -limited[old < 0.0]
    assert np.all((np.abs(result).sum(1) - np.abs(old).sum(1)) < 1.0e-8)
    assert np.isfinite(result).all() and np.array_equal(result[old >= 0.0], old[old >= 0.0])
    return result


def layers(limit, mode):
    result = {}
    for key in STORAGE:
        w = WEIGHTS[key[0], key[1], 56][52]
        new = weights(w, limit, mode)
        for point in (31, 168, 743):
            np.testing.assert_allclose(weights(w[:point], limit, mode), new[:point], atol=1.0e-10, rtol=0.0)
        result[key] = new
    return result


def one_month(when, k, start, maximum, delay, tables):
    src, left, right = reset_span(view_at(k, 0.0068 if k[0] == 2022 else 0.0), when)
    x = left * 60
    z = right * 60
    offset = int(src.clock[0])
    boundary = (EVENT - offset) // 3600 if k[0] == 2022 else -1
    mode = 0
    raw = tables[k][left:right]
    result = enact(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        raw,
        STORAGE[k][3][delay, 0.01][left:right],
        STORAGE[k][4][8][left:right],
        FEED[k][left:right],
        PRICES_FLAT[k][x:z],
        SIGNAL[k][x:z],
        start,
        maximum,
        delay // 60,
        mode,
        0,
        1,
        60,
        np.zeros(z - x),
        boundary,
        int(EVENT % 3600 // 60),
    )
    status, slot, item, gain, nav, cost, details, flags = result
    if status:
        return None, [status, int(src.clock[slot]), src.symbols[slot, item] if item >= 0 else "组合"]
    assert (flags == 0.0).all() and np.nanmin(nav) > 0.0
    np.testing.assert_allclose(details[:, :, 0].sum(1), gain, atol=1.0e-6, rtol=0.0)
    end = start + gain.sum()
    assert abs(end - nav[-1]) < 1.0e-6
    short = np.maximum(-details[:, :, 1] * src.hour[:, :, 1], 0.0)
    long = np.maximum(details[:, :, 1] * src.hour[:, :, 1], 0.0)
    short[-1] = 0.0
    long[-1] = 0.0
    settings = WEIGHTS[k[0], k[1], 56][52][left:right]
    modified = (abs(settings - raw) > 1.0e-8).any(1)
    terms = [
        len(gain),
        start,
        end,
        int(modified.sum()),
        *cost.sum(0),
        short.sum(),
        long.sum(),
        float(short.max()),
        int((short > maximum * 0.25).sum()),
        int(np.isnan(nav).sum()),
    ]
    return (terms, nav), None


def trial(job, series, history):
    cap, ratio, mode, delay = job
    header = [*job, *series]
    cash = 10000.0
    flows = []
    segments = [np.array([cash])]
    prior = ANCHORS[(cap, delay, *series)]
    for year, other, m in calendar(*series):
        ref = OLD[(cap, delay, *series, year, m + 1)]
        result, err = one_month(m, (year, other), cash, cap, delay, history)
        if err:
            return None, flows, [*header, *err]
        terms, nav = result
        end = terms[2]
        delta = end - cash - (ref.期末 - ref.期初)
        if mode == 0:
            np.testing.assert_allclose(
                [cash, end, *terms[4:7]],
                [ref.期初, ref.期末, ref.成交金额, ref.执行支出, ref.资金费],
                atol=1.0e-5,
                rtol=0.0,
            )
        flows.append([*header, year, m + 1, other, delta, *terms])
        cash = end
        segments.append(nav)
    path = np.concatenate(segments)
    assert len(path) == prior.小时 * 60 + 1
    net = cash - 10000.0
    incremental = cash - prior.期末
    assert abs(incremental - sum(row[10] for row in flows)) < 1.0e-6
    dd = drawdown(path, prior.起始)
    hours = window(path, prior.起始, 60)
    day = window(path, prior.起始, 1440)
    if mode == 0:
        np.testing.assert_allclose(
            [dd[0], hours[0], day[0]], [prior.回撤, prior.最差小时, prior.最差日], atol=1.0e-6, rtol=0.0
        )
    counts = np.asarray([row[14:] for row in flows])
    no_event = sum(r[10] for r in flows if r[7:9] != [2025, 10])
    summary = [
        *header,
        prior.小时,
        net,
        net / prior.小时,
        incremental,
        incremental / prior.小时,
        no_event / prior.小时,
        dd[0],
        dd[1],
        dd[2],
        dd[4],
        *hours[:2],
        *day[:2],
        *counts[:, :5].sum(0),
        counts[:, 5].sum() / prior.小时,
        counts[:, 6].sum() / prior.小时,
        counts[:, 7].max(),
        counts[:, 8].sum(),
        counts[:, 9].sum(),
    ]
    return summary, flows, None


def collection(job):
    options = [("原名单", 2023, 1), ("末年替换", 2023, 1), ("早期", 2022, 1)]
    options.extend(("滚动", y, m) for y in range(2023, 2026) for m in range(1, 13))
    adjusted = layers(job[1], job[2])
    return [trial(job, one, adjusted) for one in options]


def main(n):
    begin = time.time()
    assert (
        digest(SPEC) == KEY
        and all(digest(Path(f)) == h for f, h in read(SPEC)["inputs"].items())
        and 1 <= n <= 36
    )
    setup()
    choices = [(0.25, 0), *[(v, m) for v in PLAN["目标上限"] for m in range(1, 5)]]
    jobs = [
        (amount, limit, mode, lag)
        for amount in PLAN["金额"]
        for limit, mode in choices
        for lag in PLAN["延迟"]
    ]
    logs = {jobs[0]: collection(jobs[0])}
    print("目标上限", len(jobs), time.time() - begin, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(collection, task): task for task in jobs[1:]}
        for item in as_completed(active):
            logs[active[item]] = item.result()
            if len(logs) % 8 == 0:
                print("完成", len(logs), time.time() - begin, flush=True)
    cases = [q for t in jobs for q in logs[t]]
    assert len(cases) == 3276
    profiles = [r[0] for r in cases if r[0] is not None]
    flows = [line for r in cases for line in r[1]]
    gaps = [r[-1] for r in cases if r[-1] is not None]
    if not len(gaps):
        assert len(flows) == 45360
    prefix = "上限 比例 方式 延迟 样本 开始年 开始月 "
    terms = "权重变化小时 成交金额 执行支出 资金费 成交分钟合约数 平均空头 平均多头 最大空头 超过四分之一 缺失分钟"
    totals = (
        prefix
        + "经过小时 净收益 每小时 增量 每小时差 去急跌月增量 回撤 最高时点 谷底 恢复小时 最差小时 窗口小时 最差日 窗口日 "
        + terms
    )
    months = prefix + "年 月 递补 增量 小时 期初 期末 " + terms.replace("平均", "累计")
    checks = {}
    DEST.mkdir(exist_ok=True, parents=True)
    for name, cols, data in [
        ("profiles", totals, profiles),
        ("months", months, flows),
        ("failed", prefix + "状态 时点 合约", gaps),
    ]:
        assert all(len(r) == len(cols.split()) for r in data), name
        file = DEST / (name + ".csv")
        write_csv(file, cols.split(), data)
        checks[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(plan=KEY, program=digest(Path(__file__)), files=checks, seconds=time.time() - begin),
    )
    print("限额核验", len(profiles), len(flows), len(gaps), time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
