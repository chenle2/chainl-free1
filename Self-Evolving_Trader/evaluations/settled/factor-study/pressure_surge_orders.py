from __future__ import annotations
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from pressure_surge_signals import summarize
from pressure_surge_engine import enact
from pressure_shock_orders import setup, STORAGE, PRICES_FLAT, SIGNAL, OLD, ANCHORS, EVENT, FEED
from pressure_start_risk import drawdown, window, calendar
from pressure_reset_wealth import reset_span
from pressure_prepared import view_at
from pressure_net_orders import WEIGHTS
from pressure_audit import HOME

DEST = HOME / "short-surge-92"
CONFIG = DEST.with_suffix(".json")
KEY = "d9d479b4fbea5bcbb1e5b3eeddfbb70903bac55ed9dfb8a767c889a36b09dcd5"
DESIGN = read(CONFIG)["design"]
SPARSE = {}
FOCUS = [
    ("MOODENGUSDT", datetime(2025, 7, 3, 4, 2, tzinfo=timezone.utc)),
    ("PIPPINUSDT", datetime(2026, 4, 16, 5, 26, tzinfo=timezone.utc)),
]


def build(k):
    src = STORAGE[k][0]
    records = []
    tests = []
    chunks = []
    for m, (a, b) in enumerate(src.spans):
        names = src.symbols[a]
        stamp = int(src.clock[a])
        mark = PRICES_FLAT[k][a * 60 : b * 60]
        trades = FEED[k][a:b, :, :, 3:5].reshape(-1, 20, 2)
        weak = SIGNAL[k][a * 60 : b * 60]
        idx, features = summarize(mark, trades, weak)
        ends = [601, len(mark) // 2, len(mark) - 37]
        for end in ends:
            seq, values = summarize(mark[:end], trades[:end], weak[:end])
            assert [q for q in idx if q[1] < end] == seq
            np.testing.assert_allclose([v for v in features if v[0] < end], values, atol=1.0e-10, rtol=0.0)
        past = {}
        for item in features:
            i, j, *more = item
            if i - past.get(j, -61) > 60:
                outcomes = []
                for distance in DESIGN["观察"]:
                    change = mark[i + distance, j] / mark[i, j] - 1.0 if i + distance < len(mark) else np.nan
                    outcomes.append(change)
                records.append([*k, m + 1, names[j], stamp + (i + 1) * 60, *more, *outcomes])
            past[j] = i
        chunks.extend([[q, a * 60 + i, j, s] for q, i, j, s in idx])
        tests.append([*k, m + 1, len(idx), len(features), len(ends)])
    return np.asarray(chunks, dtype=np.int32).reshape(-1, 4), records, tests


def index_triggers(code):
    selected = {}
    for k, signal in SIGNAL.items():
        raw = np.zeros_like(signal)
        if code >= 0:
            lines = SPARSE[k]
            cases = lines[lines[:, 0] == code]
            _, when, slot, how = cases.T
            raw[when, 0] = 1
            raw[when, 2 + slot] = how + 1
            assert np.count_nonzero(raw[:, 2:]) == len(cases)
        selected[k] = raw
    return selected


def apply(k, month, capital, params, events, method):
    variant, ceiling, delay, wait = params
    src, left, right = reset_span(view_at(k, 0.0068 if k[0] == 2022 else 0.0), month)
    n = right - left
    delivery = (EVENT - int(src.clock[0])) // 3600 if k[0] == 2022 else -1
    base = WEIGHTS[k[0], k[1], 56][52][left:right]
    alarm = events[k][left * 60 : right * 60]
    intent = np.zeros(n * 60)
    output = []
    for paired in range(2 if variant >= 0 else 1):
        config = (
            src.hour,
            src.minute,
            src.exit,
            src.lot,
            src.spans,
            base,
            STORAGE[k][3][delay, 0.01][left:right],
            STORAGE[k][4][8][left:right],
            FEED[k][left:right],
            PRICES_FLAT[k][left * 60 : right * 60],
            alarm,
        )
        result = enact(
            *config,
            capital[paired],
            ceiling,
            delay // 60,
            method,
            paired,
            wait,
            60,
            intent,
            delivery,
            int(EVENT % 3600 // 60),
        )
        status, t, j, gains, curve, cost, data, activity = result
        if status:
            return None, [status, int(src.clock[t]), str(src.symbols[t, j]) if j >= 0 else "组合"]
        assert np.nanmin(curve) > 0.0 and abs(curve[-1] - capital[paired] - gains.sum()) < 1.0e-5
        np.testing.assert_allclose(data[:, :, 0].sum(1), gains, rtol=0.0, atol=1.0e-6)
        if paired:
            assert abs(intent.sum() - activity[:, 3].sum()) < 1.0e-6
        special = []
        for symbol, date in FOCUS:
            first = int(date.timestamp())
            idx = (first - int(src.clock[0])) // 60
            if not 1 <= idx < len(curve) - 1450 or symbol not in src.symbols[0]:
                continue
            col = list(src.symbols[0]).index(symbol)
            loc = idx // 60
            row = curve[idx - 1]
            special.append(
                [
                    symbol,
                    first,
                    row,
                    *[curve[idx - 1 + x] - row for x in DESIGN["观察"]],
                    data[loc - 1, col, 1],
                    data[loc, col, 1],
                    src.hour[loc, col, 0] * data[loc - 1, col, 1],
                ]
            )
        output.append((gains, curve, cost.sum(0), activity.sum(0), special))
    return output, None


def run_group(params):
    variant, ceiling, lag, wait = params
    choices = [
        ("原名单", 2023, 1),
        ("末年替换", 2023, 1),
        ("早期", 2022, 1),
        ("滚动", 2025, 7),
        ("滚动", 2025, 10),
    ]
    events = index_triggers(variant)
    results = []
    flows = []
    observations = []
    broken = []
    versions = range(2 if variant >= 0 else 1)
    for sample in choices:
        head = [*params, *sample]
        cash = [10000.0, 10000.0]
        edges = [[np.array([10000.0])] for _ in versions]
        terms = [[] for _ in versions]
        reference = (ceiling, lag, *sample)
        old = ANCHORS[reference]
        error = None
        for year, other, m in calendar(*sample):
            row = OLD[(*reference, year, m + 1)]
            portfolio, error = apply((year, other), m, cash, params, events, 2 if variant >= 0 else 0)
            if error:
                broken.append([*head, *error])
                break
            for paired, (gain, curve, charges, effects, special) in enumerate(portfolio):
                updated = cash[paired] + gain.sum()
                delta = gain.sum() - row.期末 + row.期初
                amounts = [
                    *head,
                    paired,
                    year,
                    m + 1,
                    other,
                    cash[paired],
                    updated,
                    delta,
                    *charges,
                    *effects,
                ]
                if variant < 0:
                    assert abs(delta) < 1.0e-6
                flows.append(amounts)
                terms[paired].append(amounts)
                observations.extend([*head, paired, *r] for r in special)
                cash[paired] = updated
                edges[paired].append(curve)
        if error:
            continue
        for paired in versions:
            nav = np.concatenate(edges[paired])
            assert len(nav) == old.小时 * 60 + 1
            dd = drawdown(nav, old.起始)
            fall = window(nav, old.起始, 60)
            daily = window(nav, old.起始, 1440)
            if variant < 0:
                np.testing.assert_allclose(
                    [dd[0], fall[0], daily[0], cash[paired]],
                    [old.回撤, old.最差小时, old.最差日, old.期末],
                    atol=1.0e-6,
                    rtol=0.0,
                )
            change = cash[paired] - old.期末
            records = terms[paired]
            nonshock = sum(row[13] for row in records if row[8:10] != [2025, 10])
            assert abs(sum(row[13] for row in records) - change) < 1.0e-6
            activity = np.asarray([row[14:] for row in records]).sum(0)
            results.append(
                [
                    *head,
                    paired,
                    old.小时,
                    cash[paired],
                    (cash[paired] - 10000.0) / old.小时,
                    change,
                    change / old.小时,
                    nonshock / old.小时,
                    dd[0],
                    dd[2],
                    fall[0],
                    fall[1],
                    daily[0],
                    daily[1],
                    int(np.isnan(nav).sum()),
                    *activity,
                ]
            )
    return results, flows, observations, broken


def main(n):
    started = time.time()
    assert digest(CONFIG) == KEY and all(digest(Path(k)) == v for k, v in read(CONFIG)["inputs"].items())
    setup()
    tests = []
    raw = []
    for k in STORAGE:
        slots, items, review = build(k)
        raw.extend(items)
        tests.extend(review)
        SPARSE[k] = slots
        print(k, len(items), len(slots), time.time() - started, flush=True)
    jobs = [
        (code, amount, lag, wait)
        for code in range(-1, len(DESIGN["方案"]))
        for amount in DESIGN["仓位上限"]
        for lag in DESIGN["常规延迟"]
        for wait in DESIGN["保护等待"]
        if code >= 0 or wait == 1
    ]
    prepared = {jobs[0]: run_group(jobs[0])}
    print("基准通过", time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(run_group, k): k for k in jobs[1:]}
        for f in as_completed(tasks):
            prepared[tasks[f]] = f.result()
            if len(prepared) % 12 == 0:
                print(len(prepared), time.time() - started, flush=True)
    paths, months, focus, failures = ([v for k in jobs for v in prepared[k][i]] for i in range(4))
    header = "条件 上限 延迟 等待 样本 开始年 开始月 "
    trade = "成交额 执行支出 资金费 成交分钟合约数 警告 计划减仓 减仓名义 同额目标 禁止增加 减仓分钟 保护小时 临时成交 保护下买回"
    summary = (
        header
        + "同额 小时 期末 每小时 增量 每小时差 去急跌月增量 回撤 低点 最差小时 窗口小时 最差日 窗口日 缺失分钟 "
        + trade
    )
    ledger = header + "同额 年 月 递补 期初 期末 增量 " + trade
    changes = " ".join("观察" + str(k) for k in DESIGN["观察"])
    interesting = header + "同额 合约 起点 期初 " + changes + " 原数量 期末数量 原敞口"
    signature = (
        "年 递补 月 合约 触发时点 短期涨幅 短期超额 小时涨幅 小时超额 主动买入 相对成交 市场普跌 " + changes
    )
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, columns, records in [
        ("tests", "年 递补 月 信号 机会 截断", tests),
        ("signals", signature, raw),
        ("profiles", summary, paths),
        ("months", ledger, months),
        ("cases", interesting, focus),
        ("failed", header + "状态 时间 合约", failures),
    ]:
        assert all(len(row) == len(columns.split()) for row in records), name
        dest = DEST / (name + ".csv")
        write_csv(dest, columns.split(), records)
        files[dest.name] = digest(dest)
    scripts = {
        key: digest(Path(__file__).with_name(key))
        for key in ("pressure_surge_orders.py", "pressure_surge_engine.py", "pressure_surge_signals.py")
    }
    frozen(DEST / "proof.json", dict(plan=KEY, code=scripts, files=files, seconds=time.time() - started))
    print("核对", len(paths), len(months), len(raw), len(focus), len(failures), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
