from __future__ import annotations
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_shock_observation import DEST as MARKET, OUTPUT, SAMPLES
from pressure_shock_execution import enact
from pressure_start_risk import DEST as PRIOR, calendar, window, drawdown
from pressure_mark_validation import load, STORAGE, PRICES, EVENT
from pressure_prepared import view_at
from pressure_reset_wealth import reset_span
from pressure_net_orders import WEIGHTS

DEST = HOME / "shock-orders-87"
PLAN = DEST.with_suffix(".json")
KEY = "98fe2b01ff3aa298b74fe002d4cc2dbefa43ce126eb6e8f49373f8bcc39afb9b"
SPEC = read(PLAN)["design"]
FEED = {}
PRICES_FLAT = {}
SIGNAL = {}
ANCHORS = {}
OLD = {}
PICK = 1760131200


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    evidence = read(MARKET / "proof.json")
    assert evidence["source"] == digest(Path(__file__).with_name("pressure_shock_observation.py"))
    previous = read(PRIOR / "proof.json")
    assert all(digest(PRIOR / f) == h for f, h in previous["files"].items())
    load()
    for y, o in SAMPLES:
        k = y, o
        path = MARKET / f"{y}-{o}.npy"
        assert digest(path) == evidence["states"][path.name]
        quotes = MARKET / "eligible-hours.npy" if y == 2022 else OUTPUT / path.name
        assert digest(quotes) == evidence["trades"][path.name]
        FEED[k] = np.load(quotes, allow_pickle=False, mmap_mode="r")
        SIGNAL[k] = np.load(path, allow_pickle=False).reshape(-1, 22)
        PRICES_FLAT[k] = np.ascontiguousarray(PRICES[k][:, :, :, 3]).reshape(-1, 20)
        assert len(FEED[k]) * 60 == len(SIGNAL[k]) == len(PRICES_FLAT[k])
    for record in tab(PRIOR / "profiles.csv").itertuples():
        ANCHORS[record.上限, record.延迟, record.样本, record.开始年, record.开始月] = record
    for r in tab(PRIOR / "months.csv").itertuples():
        OLD[r.上限, r.延迟, r.样本, r.开始年, r.开始月, r.年, r.月] = r
    print("行情齐备", len(ANCHORS), len(OLD), flush=True)


def engine(k, month, initial, amount, delay, variant, wait, paired_reference):
    src, a, b = reset_span(view_at(k, 0.0068 if k[0] == 2022 else 0.0), month)
    _, mode, paired = SPEC["方案"][variant]
    first = int(src.clock[0])
    cutoff = (EVENT - first) // 3600 if k[0] == 2022 else -1
    t = int(EVENT % 3600 // 60)
    weights = WEIGHTS[k[0], k[1], 56][52][a:b]
    result = enact(
        src.hour,
        src.minute,
        src.exit,
        src.lot,
        src.spans,
        weights,
        STORAGE[k][3][delay, 0.01][a:b],
        STORAGE[k][4][8][a:b],
        FEED[k][a:b],
        PRICES_FLAT[k][a * 60 : b * 60],
        SIGNAL[k][a * 60 : b * 60],
        initial,
        amount,
        delay // 60,
        mode,
        paired,
        wait,
        SPEC["限制分钟"],
        paired_reference,
        cutoff,
        t,
    )
    return src, result


def compare(sample, amount, delay, variant, wait):
    key = (amount, delay, *sample)
    start_cash = 10000.0
    reference_start = 10000.0
    head = [amount, delay, variant, wait, *sample]
    full = [np.array([start_cash])]
    lines = []
    entries = []
    coin_profit = {}
    traces = []
    for y, o, month in calendar(*sample):
        k = y, o
        pos = OLD[(*key, y, month + 1)]
        assert pos.起始 == int(STORAGE[k][0].clock[STORAGE[k][0].spans[month, 0]])
        expected = pos.截止 - pos.起始
        requests = np.zeros(expected // 60, dtype=float)
        if variant == 10:
            _, reference = engine(k, month, reference_start, amount, delay, 2, wait, requests)
            assert not reference[0]
            reference_start += reference[3].sum()
        src, result = engine(k, month, start_cash, amount, delay, variant, wait, requests)
        code, index, slot, pnl, nav, totals, ledger, journal = result
        if code:
            return (
                None,
                lines,
                entries,
                traces,
                [],
                [*head, code, int(src.clock[index]), str(src.symbols[index, slot]) if slot >= 0 else "组合"],
            )
        assert expected == len(nav) * 60 and np.nanmin(nav) > 0.0
        np.testing.assert_allclose(ledger[:, :, 0].sum(1), pnl, atol=1.0e-6, rtol=0.0)
        final = start_cash + pnl.sum()
        assert abs(nav[-1] - final) < 1.0e-6
        close = totals.sum(0)
        if variant == 0:
            np.testing.assert_allclose(
                [start_cash, final, close[0], close[1], close[2]],
                [pos.期初, pos.期末, pos.成交金额, pos.执行支出, pos.资金费],
                atol=1.0e-5,
                rtol=0.0,
            )
        if variant == 10:
            np.testing.assert_allclose(journal[:, 3].sum(), requests.sum(), atol=1.0e-6, rtol=0.0)
        for j, name in enumerate(src.symbols[0]):
            if name not in coin_profit:
                coin_profit[name] = np.zeros(3)
            coin_profit[name] += ledger[:, j, [0, 2, 3]].sum(0)
        summary = journal.sum(0)
        lines.append(
            [
                *head,
                y,
                month + 1,
                o,
                pos.起始,
                pos.截止,
                start_cash,
                final,
                len(pnl),
                pnl.sum(),
                pnl.sum() - (pos.期末 - pos.期初),
                *close,
                *summary,
            ]
        )
        if y == 2025 and month == 9:
            distance = (PICK - pos.起始) // 60
            for i in [-80, -30, -26, -20, -15, -10, -5, 0, 1, 2, 3, 5, 10, 15, 20, 30, 60, 180, 360, 1440]:
                entries.append([*head, i, nav[distance - 1 + i]])
        if variant in (0, 2, 10) and wait == 1 and sample[0] in ("原名单", "早期"):
            for h in np.flatnonzero((journal[:, 0] > 0.0) | (journal[:, 5] > 0.0) | (journal[:, 7] > 0.0)):
                traces.append([*head, int(src.clock[h]), pnl[h], *journal[h]])
        start_cash = final
        full.append(nav)
    nav = np.concatenate(full)
    origin = lines[0][10]
    end = lines[-1][11]
    hours = (end - origin) // 3600
    assert len(nav) == hours * 60 + 1
    control = ANCHORS[key]
    risk = drawdown(nav, origin)
    periods = [v for width in (60, 1440, 43200) for v in window(nav, origin, width)]
    if variant == 0:
        np.testing.assert_allclose(
            [start_cash, risk[0], periods[0], periods[4], periods[8]],
            [control.期末, control.回撤, control.最差小时, control.最差日, control.最差月],
            atol=1.0e-6,
            rtol=0.0,
        )
    amount_change = start_cash - control.期末
    delta = sum(line[16] for line in lines)
    assert abs(delta - amount_change) < 1.0e-6
    omit = sum(line[16] for line in lines if line[7:9] != [2025, 10])
    results = [
        *head,
        origin,
        end,
        hours,
        start_cash,
        (start_cash - 10000.0) / hours,
        amount_change,
        amount_change / hours,
        omit / hours,
        int(np.isnan(nav).sum()),
        *risk,
        *periods,
        *np.asarray([line[17:] for line in lines]).sum(0),
    ]
    coins = [[*head, s, *coin_profit[s]] for s in sorted(coin_profit)]
    assert abs(sum(r[8] for r in coins) - (start_cash - 10000.0)) < 1.0e-6
    return results, lines, entries, traces, coins, None


def run(job):
    selection = [
        ("原名单", 2023, 1),
        ("末年替换", 2023, 1),
        ("早期", 2022, 1),
        ("滚动", 2025, 7),
        ("滚动", 2025, 10),
    ]
    return [compare(sample, *job) for sample in selection]


def main(n):
    assert 1 <= n <= 36
    begin = time.time()
    setup()
    jobs = [
        (amount, delay, variant, wait)
        for amount in SPEC["仓位上限"]
        for delay in SPEC["常规延迟"]
        for variant in range(len(SPEC["方案"]))
        for wait in SPEC["保护等待"]
        if variant != 0 or wait == 1
    ]
    outcomes = {jobs[0]: run(jobs[0])}
    print("重现月度和分钟基准", jobs[0], time.time() - begin, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(run, k): k for k in jobs[1:]}
        for job in as_completed(pending):
            outcomes[pending[job]] = job.result()
            if len(outcomes) % 10 == 0:
                print("完成", len(outcomes), time.time() - begin, flush=True)
    records = [r for k in jobs for r in outcomes[k]]
    assert len(records) == 620
    final = [r[0] for r in records if r[0] is not None]
    failed = [r[-1] for r in records if r[-1] is not None]
    labels, events, trace, coins = ([x for row in records for x in row[i]] for i in (1, 2, 3, 4))
    head = "上限 延迟 行动 等待 样本 开始年 开始月 "
    monitor = "变更次数 计划减仓 减仓名义 对照目标 禁止增加 减仓分钟 保护小时 临时成交 保护下买回"
    group = "成交额 执行支出 资金费 成交分钟合约数 " + monitor
    timepoints = " ".join(f"最差{v} 窗口{v} 连续{v} 缺少端点{v}" for v in ["小时", "日", "月"])
    summary = (
        head
        + "起始 截止 小时 期末 每小时 增量 每小时差 去急跌月增量 缺少分钟 回撤 最高时点 低点 恢复时点 恢复小时 下跌小时 回撤金额 "
        + timepoints
        + " "
        + group
    )
    month = head + "年 月 递补 起始 截止 期初 期末 小时 净额 增量 " + group
    files = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for title, columns, data in [
        ("performance", summary, final),
        ("months", month, labels),
        ("events", head + "相对分钟 估值", events),
        ("trace", head + "时间 净额 " + monitor, trace),
        ("contracts", head + "合约 净收益 执行支出 资金费", coins),
        ("invalid", head + "状态 时刻 合约", failed),
    ]:
        assert all(len(row) == len(columns.split()) for row in data), title
        file = DEST / (title + ".csv")
        write_csv(file, columns.split(), data)
        files[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            study=KEY,
            script=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pressure_shock_execution.py")),
            basis=digest(PRIOR / "proof.json"),
            files=files,
            elapsed=time.time() - begin,
        ),
    )
    print(
        "核对", len(final), len(labels), len(events), len(trace), len(coins), len(failed), time.time() - begin
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
