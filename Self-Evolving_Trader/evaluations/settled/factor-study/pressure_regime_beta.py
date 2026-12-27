from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_prepared import STORAGE, MARKETS, RULES, view_at
from pressure_taper_engine import simulate
from pressure_deadline_select import setup as prepare, DEST as BENCHMARK, STUDY as DELIVERY
from pressure_net_orders import STUDY as SCHEDULE, WEIGHTS
from pressure_turnover_tilt import price_history

PLAN = HOME / "market-direction-81.json"
KEY = "a9acd85034511b7b0e3a66fe2c1db46853bc226d0e5b0c396ae85079d4f309c0"
SPEC = read(PLAN)["design"]
DEST = HOME / "market-direction-81"
LEVELS = {}
REFERENCE = {}


def moment(series, t, width):
    total = np.cumsum(series, axis=0)
    return total[t] - total[t - width]


def betas(x, y, when, valid, width):
    n = moment(valid.astype(float), when, width)
    m = np.maximum(1.0, n)
    xi = moment(x * valid, when, width)
    yi = moment(y * valid, when, width)
    var = moment(x * x * valid, when, width) - xi**2 / m
    cov = moment(x * y * valid, when, width) - xi * yi / m
    raw = np.divide(cov, var, out=np.ones_like(var), where=(var > 1.0e-10) & (n >= width / 2))
    return np.clip(0.75 * raw + 0.25, 0.0, 3.0)


def terms(price, volume, size, btc):
    w = np.arange(958, 958 + size)
    quotes = price[: 958 + size]
    live = volume[: 958 + size] > 0.0
    ret = np.diff(np.log(quotes), axis=0, prepend=np.log(quotes[:1]))
    valid = live & np.vstack((live[:1], live[:-1]))
    assert np.isfinite(ret).all()
    market = np.where(valid, ret, 0.0).sum(1) / np.maximum(1.0, valid.sum(1))
    day = quotes[w] / quotes[w - 24] - 1.0
    allowed = live[w] & live[w - 24]
    up = ((day > 0.0) & allowed).sum(1) / np.maximum(1, allowed.sum(1))
    down = ((day < 0.0) & allowed).sum(1) / np.maximum(1, allowed.sum(1))
    matrix = []
    events = []
    for width in (168, 72, 336):
        for x, ok in ((ret[:, btc], valid[:, btc]), (market, valid.sum(1) > 0)):
            matrix.append(betas(x[:, None], ret, w, valid & ok[:, None], width))
            daily = moment(x, w, 24)
            long = moment(x, w, 168)
            high = moment(x * x, w, 24) / 24.0 > 2.25 * moment(x * x, w, 168) / 168.0
            events.append(np.column_stack((daily, high, long * daily < 0.0, np.maximum(up, down) >= 0.70)))
    matrix.append(np.ones_like(matrix[0]))
    events.append(events[1])
    return np.stack(matrix), np.stack(events)


def context(key):
    view = STORAGE[key][0]
    vectors = []
    for (a, b), (price, volume) in zip(view.spans, price_history(key, view), strict=True):
        btc = list(view.symbols[a]).index("BTCUSDT")
        full = terms(price, volume, b - a, btc)
        prior = terms(price[:1106], volume[:1106], 148, btc)
        for expected, actual in zip(full, prior, strict=True):
            np.testing.assert_allclose(expected[:, :148], actual, rtol=0.0, atol=1.0e-11)
        vectors.append(full)
    return key, tuple(np.concatenate(m, axis=1) for m in zip(*vectors, strict=True))


def tilt(w, exposure, spec, option):
    predictor, minimum, cut, action, state, _ = option
    if not predictor:
        return w
    beta = exposure[predictor - 1]
    factor = spec[predictor - 1]
    risk = np.sum(w * beta, axis=1, keepdims=True)
    trigger = abs(risk) > minimum
    direct = w * risk > 0.0
    if state == 1:
        trigger &= risk * factor[:, 0:1] < 0.0
    elif state:
        trigger &= factor[:, state - 1 : state] > 0.0
    size = np.where(direct, w, 0.0)
    aligned = abs(np.sum(size * beta, axis=1, keepdims=True))
    portion = np.where(trigger, cut * (abs(risk) - minimum) / np.maximum(1.0e-10, aligned), 0.0)
    assert (portion <= cut + 1.0e-8).all()
    reduced = w - size * portion
    if action == 2:
        total = abs(w).sum(1, keepdims=True)
        ratio = np.divide(
            abs(reduced).sum(1, keepdims=True), total, out=np.ones_like(total), where=total > 1.0e-10
        )
        alternative = np.where(trigger, w * ratio, w)
        np.testing.assert_allclose(abs(reduced).sum(1), abs(alternative).sum(1), rtol=0.0, atol=1.0e-8)
        reduced = alternative
    assert (
        np.isfinite(reduced).all() and np.all(abs(reduced) <= abs(w) + 1.0e-9) and np.all(reduced * w >= 0.0)
    )
    return reduced


def setup(n):
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    prepare()
    assert digest(BENCHMARK / "annual.csv") == read(BENCHMARK / "proof.json")["files"]["annual.csv"]
    for r in tab(BENCHMARK / "annual.csv").itertuples():
        if r.方法 != 23 or r.方案 not in SPEC["策略"]:
            continue
        REFERENCE[r.方案, r.相位, r.延迟, r.复投, r.年, r.递补] = (r.期初, r.期末, r.执行支出, r.资金费)
    assert len(REFERENCE) == 144
    with ProcessPoolExecutor(max_workers=min(6, n), mp_context=get_context("fork")) as pool:
        for key, value in pool.map(context, MARKETS):
            LEVELS[key] = value
    print("资金基准", len(REFERENCE), flush=True)


def group(job):
    method, action = job
    targets = {}
    activity = []
    for key in MARKETS:
        original = WEIGHTS[key[0], key[1], 56][method]
        modified = tilt(original, *LEVELS[key], SPEC["方案"][action])
        delta = abs(original - modified).sum(1)
        activity.append(
            [method, action, *key, int((delta > 1.0e-8).sum()), float(delta.mean()), float(delta.max())]
        )
        targets[key] = modified
    _, stride, turn, _, _ = SCHEDULE["选项"][method]
    horizon, pace, ending, conditional, _ = DELIVERY["参数"][23]
    safety = SCHEDULE["预防"]
    _, mode, _, _, cap = RULES["规则"][safety]
    annual = []
    overall = []
    misses = []
    tests = []
    cashflows = []
    options = [
        (p, d, f, s, c)
        for p in range(stride)
        for d in (180, 600)
        for f in (0, 1)
        for s in SPEC["参与率"]
        for c in (0, 1)
    ]
    for p, d, f, s, c in options:
        prefix = [method, action, p, d, f, s, c]
        initial = 10000.0
        stored = None
        pieces = []
        for key in MARKETS:
            y, o = key
            label = [*prefix, y, o]
            if y == 2023:
                initial = 10000.0
            if o:
                initial = stored
            elif y == 2026:
                stored = initial
            if initial is None:
                misses.append([*label, 4, 0, "上一时段未完成"])
                continue
            src = view_at(key, 0.0068 if y == 2022 else 0.0)
            args = np.array([initial, 10000.0, f, *SPEC["成本"][c], 4.0, s, turn])
            trigger = np.arange(len(src.clock)) % stride == p
            volume = STORAGE[key][3][d, s]
            risk = STORAGE[key][4][safety]
            results = simulate(
                src.hour,
                src.minute,
                src.exit,
                src.lot,
                src.spans,
                targets[key],
                trigger,
                d // 60,
                args,
                False,
                ending,
                horizon,
                pace,
                conditional,
                volume,
                risk,
                mode,
                cap,
                np.zeros(3),
            )
            code, t, j, net, gross, _, stats, _ = results
            if code:
                misses.append([*label, code, int(src.clock[t]), src.symbols[t, j] if j >= 0 else "净值"])
                initial = None
                continue
            end = initial + net.sum()
            if not action and s == 0.01 and not c:
                expected = REFERENCE[method, p, d, f, y, o]
                error = abs(np.subtract([initial, end, stats[1], stats[2]], expected))
                assert error.max() < 1.0e-5
                tests.append([*label, *error])
            nav = initial + np.r_[0.0, net.cumsum()]
            dd = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
            hourly = 100.0 * np.min(net / nav[:-1])
            annual.append(
                [
                    *label,
                    initial,
                    end,
                    net.mean(),
                    dd,
                    hourly,
                    stats[0],
                    stats[1],
                    stats[2],
                    gross.mean(),
                    stats[3],
                ]
            )
            initial = end
            if y == 2022:
                continue
            if y < 2026:
                pieces.append(net)
                continue
            if len(pieces) < 3:
                continue
            curve = np.concatenate([*pieces, net])
            nav = 10000.0 + np.r_[0.0, curve.cumsum()]
            assert len(curve) == 34896 and abs(nav[-1] - end) < 1.0e-5
            daily = curve.reshape(-1, 24).sum(1)
            cashflows.append(daily)
            overall.append(
                [
                    *prefix,
                    o,
                    curve.mean(),
                    curve.sum(),
                    100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav)),
                    100 * np.min(curve / nav[:-1]),
                    100.0 * np.min(daily / nav[:-1:24]),
                    np.log(end / 10000.0) * 1.0e4 / len(curve),
                ]
            )
    return annual, overall, activity, misses, tests, cashflows


def main(n):
    now = time.time()
    setup(n)
    jobs = [(i, j) for i in SPEC["策略"] for j in range(len(SPEC["方案"]))]
    result = {jobs[0]: group(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        work = {pool.submit(group, k): k for k in jobs[1:]}
        for f in as_completed(work):
            result[work[f]] = f.result()
            if len(result) % 15 == 0:
                print(len(result), time.time() - now, flush=True)
    annual, profiles, changes, bad, checks, cash = ([v for k in jobs for v in result[k][i]] for i in range(6))
    assert len(profiles) == len(cash) and len(checks) == 144
    DEST.mkdir(parents=True, exist_ok=True)
    prefix = "策略 措施 起点 延迟 复投 参与率 高成本 "
    period = prefix + "年 递补 "
    files = {}
    for stem, field, rows in [
        ("annual", period + "期初 期末 每小时 回撤 最差小时 成交额 费用 资金费 平均持仓 成交数", annual),
        ("paths", prefix + "递补 每小时 净额 回撤 最差小时 最差日 几何基点", profiles),
        ("activity", "策略 措施 年 递补 改变 均值 最大", changes),
        ("invalid", period + "状态 时间 合约", bad),
        ("checks", period + "期初差 期末差 费用差 资金费差", checks),
    ]:
        labels = field.split()
        assert all(len(row) == len(labels) for row in rows)
        target = DEST / (stem + ".csv")
        write_csv(target, labels, rows)
        files[target.name] = digest(target)
    target = DEST / "daily.npz"
    np.savez_compressed(target, days=np.stack(cash))
    files[target.name] = digest(target)
    frozen(
        DEST / "proof.json",
        dict(program=digest(Path(__file__)), plan=KEY, files=files, seconds=time.time() - now),
    )
    print("年度与累计", len(annual), len(profiles), len(bad), len(checks), time.time() - now)


if __name__ == "__main__":
    main(int(sys.argv[1]))
