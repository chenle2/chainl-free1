from __future__ import annotations
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_start_risk import calendar, DEST as PRIOR
from pressure_deadline_select import setup, simulate, STORAGE, WEIGHTS, view_at, reset_span
from pressure_recent_asset import change

SPEC = HOME / "leave-asset-99.json"
KEY = "9a19256b795705a6808e9f0078b8081873ef4b980e38712ec49c756844e63336"
DEST = SPEC.with_suffix("")
PLAN = read(SPEC)["design"]
REFERENCE = {}
MONTHS = {}
BASE = {}
LABELS = ("早期", "原名单", "末年替换")


def walk(labels):
    return calendar(labels, 2022 if labels == "早期" else 2023, 1)


def open_month(key):
    y, o, m = key
    return reset_span(view_at((y, o), 0.0068 if y == 2022 else 0.0), m)


def replay(k, ceiling, delay, capital, w):
    y, o, m = k
    panel, a, b = MONTHS[k]
    meta = np.array([capital, ceiling, 0.0, 7.5, 2.0, 4.0, 0.01, 0.01])
    orders = np.ones(b - a, dtype=np.bool_)
    depth = STORAGE[y, o][3][delay, 0.01][a:b]
    risk = STORAGE[y, o][4][8][a:b]
    status, t, j, net, exposure, contribution, stats, _ = simulate(
        panel.hour,
        panel.minute,
        panel.exit,
        panel.lot,
        panel.spans,
        w,
        orders,
        delay // 60,
        meta,
        False,
        6,
        8,
        3,
        1,
        depth,
        risk,
        2,
        0.05,
        np.zeros(3),
    )
    if status:
        return None, [int(panel.clock[t]), status, panel.symbols[t, j] if j >= 0 else "组合"]
    balance = capital + np.r_[0.0, net.cumsum()]
    pnl = net.sum()
    assert abs(pnl - contribution[m].sum()) < 1.0e-6
    info = np.array(
        [
            pnl,
            exposure.mean(),
            stats[0],
            stats[1],
            stats[2],
            stats[4],
            stats[5],
            stats[6],
            np.min(balance),
            np.max(balance),
            100.0 * np.max(1.0 - balance / np.maximum.accumulate(balance)),
            100.0 * np.min(net / balance[:-1]),
        ]
    )
    return (info, contribution[m]), None


def baseline():
    setup()
    for line in tab(PRIOR / "months.csv").itertuples():
        if line.样本 in LABELS and line.上限 in PLAN["金额"]:
            REFERENCE[line.样本, line.上限, line.延迟, line.年, line.月 - 1] = line
    for label in LABELS:
        for k in walk(label):
            MONTHS[k] = open_month(k)
    assert len(MONTHS) == 72
    rows = []
    checks = []
    for k, (source, a, b) in sorted(MONTHS.items()):
        y, o, m = k
        group = "早期" if y == 2022 else ("原名单" if not o else "末年替换")
        w = WEIGHTS[y, o, 56][52][a:b]
        names = list(source.symbols[0])
        for v in PLAN["金额"]:
            for delay in PLAN["延迟"]:
                ref = REFERENCE[group, v, delay, y, m]
                observed, failed = replay(k, v, delay, ref.期初, w)
                assert not failed
                values, sides = observed
                actual = [ref.期初 + values[0], *values[2:5]]
                expected = [ref.期末, ref.成交金额, ref.执行支出, ref.资金费]
                np.testing.assert_allclose(actual, expected, atol=1.0e-5, rtol=0.0)
                BASE[k, v, delay] = (values, sides)
                checks.append([y, o, m + 1, v, delay, *np.subtract(actual, expected)])
                for index, name in enumerate(names):
                    rows.append(
                        [y, o, m + 1, v, delay, name, sides[index], int(np.count_nonzero(w[:, index]))]
                    )
    return rows, checks


def scenario(code):
    coin, kind = code
    experiments = {}
    for k, (panel, a, b) in sorted(MONTHS.items()):
        y, o, m = k
        w = WEIGHTS[y, o, 56][52][a:b]
        names = list(panel.symbols[0])
        j = names.index(coin) if kind and coin in names else -1
        active = j >= 0 and np.any(w[:, j] != 0.0)
        masked, miss = change(w, j, kind) if active else (w, 0.0)
        experiments[k] = masked, miss, j, active
    history = []
    detail = []
    gaps = []
    for amount in PLAN["金额"]:
        for lag in PLAN["延迟"]:
            for label in LABELS:
                prefix = [coin, kind, amount, lag, label]
                equity = peak = 10000.0
                draw = 0.0
                length = 0
                worst = 0.0
                counter = []
                failed = None
                for k in walk(label):
                    year, o, m = k
                    source, a, b = MONTHS[k]
                    position, unused, j, active = experiments[k]
                    row = REFERENCE[label, amount, lag, year, m]
                    actual, parts = BASE[k, amount, lag]
                    direct = parts[j] if j >= 0 else 0.0
                    key = [*prefix, year, m + 1, o]
                    if active:
                        same, failed = replay(k, amount, lag, row.期初, position)
                        if failed:
                            gaps.append([*key, "同额", *failed])
                            break
                        assert abs(same[1][j]) < 1.0e-7
                        standardized = same[0]
                    else:
                        assert abs(direct) < 1.0e-7
                        standardized = actual
                    if abs(row.期初 - equity) < 1.0e-8:
                        current = standardized
                    else:
                        score, failed = replay(k, amount, lag, equity, position)
                        if failed:
                            gaps.append([*key, "连续", *failed])
                            break
                        current = score[0]
                    change_now = standardized[0] - actual[0]
                    change_total = current[0] - actual[0]
                    relief = change_now + direct
                    item = [
                        *key,
                        int(active),
                        b - a,
                        equity,
                        equity + current[0],
                        actual[0],
                        direct,
                        standardized[0],
                        change_now,
                        change_total,
                        relief,
                        unused / (b - a),
                        *current[1:8],
                    ]
                    detail.append(item)
                    counter.append(
                        [
                            direct,
                            change_now,
                            relief,
                            int(active),
                            int(actual[0] > 0.0 and standardized[0] <= 0.0),
                            int(actual[0] <= 0.0 and standardized[0] > 0.0),
                            current[6],
                        ]
                    )
                    draw = max(draw, float(current[10]), 100.0 * (1.0 - current[8] / peak))
                    peak = max(peak, current[9])
                    worst = min(worst, float(current[11]))
                    equity += current[0]
                    length += b - a
                if failed:
                    continue
                ref = REFERENCE[label, amount, lag, year, m].期末
                results = np.asarray(counter)
                assert length == (8760 if label == "早期" else 34896)
                if not kind:
                    assert abs(equity - ref) < 1.0e-5
                history.append(
                    [
                        *prefix,
                        length,
                        equity,
                        equity - 10000.0,
                        (equity - 10000.0) / length,
                        equity - ref,
                        (equity - ref) / length,
                        draw,
                        worst,
                        *results.sum(0),
                    ]
                )
    return history, detail, gaps


def main(workers):
    started = time.time()
    assert digest(SPEC) == KEY and all(digest(Path(f)) == v for f, v in read(SPEC)["inputs"].items())
    assert digest(PRIOR / "months.csv") == read(PRIOR / "proof.json")["files"]["months.csv"]
    assert 1 <= workers <= 36
    assets, checks = baseline()
    tokens = sorted({s for p, _, _ in MONTHS.values() for s in p.symbols[0]})
    jobs = [("全部", 0), *[(name, i) for name in tokens for i in (1, 2)]]
    results = {jobs[0]: scenario(jobs[0])}
    print("基准通过", len(checks), len(tokens), time.time() - started, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as executor:
        pending = {executor.submit(scenario, k): k for k in jobs[1:]}
        for f in as_completed(pending):
            results[pending[f]] = f.result()
            if len(results) % 50 == 0:
                print("完成", len(results), time.time() - started, flush=True)
    accounts, months, failures = ([row for k in jobs for row in results[k][i]] for i in range(3))
    assert len(failures) + len(accounts) == len(jobs) * 12 and len(assets) == 5760
    common = "合约 方式 上限 延迟 样本 "
    prefix = common + "年 月 递补 "
    annual = (
        common
        + "小时 期末 净收益 每小时 总增量 每小时差 回撤 最差小时 原始贡献 同额增量 其它合约增量 生效月 盈转亏 亏转盈 未成交"
    )
    split = (
        prefix
        + "触发 小时 期初 期末 原始净额 原始贡献 同额净额 同额增量 连续增量 其它合约增量 保留现金 平均持仓 成交额 执行支出 资金费 部分 未成交 未成交额"
    )
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, columns, records in [
        ("accounts", annual, accounts),
        ("months", split, months),
        ("checks", "年 递补 月 上限 延迟 期末差 成交差 执行差 资金费差", checks),
        ("assets", "年 递补 月 上限 延迟 合约 贡献 目标小时", assets),
        ("missing", prefix + "类别 时点 状态 合约", failures),
    ]:
        assert all(len(row) == len(columns.split()) for row in records), name
        path = DEST / (name + ".csv")
        write_csv(path, columns.split(), records)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            files=files,
            contracts=len(tokens),
            seconds=time.time() - started,
        ),
    )
    print("核对全部路径", len(accounts), len(months), len(failures), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
