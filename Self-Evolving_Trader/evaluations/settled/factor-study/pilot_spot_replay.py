from __future__ import annotations
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.basket import timestamp, utc
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from pilot_spot_archives import ROOT as SOURCE
from pilot_public_book import ROOT as VENUE
from pilot_spot_engine import evaluate, trend
from pressure_audit import HOME

PLAN = HOME / "slow-spot-113.json"
KEY = "eb3c5166c4791ffb054e4594bea8f9ce4118400df7e90db68c81745fae7d039c"
SPEC = read(PLAN)["design"]
DEST = PLAN.with_suffix("")
ORIGIN = timestamp("2021-01-01")
TIMES = [
    ("早期", "2022-01-01", "2023-01-01"),
    ("四年", "2023-01-01", "2026-12-25"),
    ("近期", "2026-12-25", "2026-12-28"),
]
STORE = {}


def load():
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    market = read(SOURCE / "proof.json")
    rules = read(VENUE / "1798423200/intent.json")["rules"]["spot"]["rules"]
    series = []
    for s in SPEC["标的"]:
        path = SOURCE / "minute" / (s + ".npy")
        assert digest(path) == market["symbols"][s]
        series.append(np.load(path, mmap_mode="r", allow_pickle=False))
    ticks = np.stack(series, axis=1)
    assert len(ticks) % 1440 == 0
    close = ticks[1439::1440, :, 3]
    signal, _, _ = trend(close)
    for end in (370, 859, 1548, len(close) - 2):
        shorter, _, _ = trend(close[:end])
        np.testing.assert_array_equal(shorter, signal[:end])
    step, tick, floor = tuple(
        np.array([float(rules[s][k]) for s in SPEC["标的"]]) for k in ("step", "tick", "notional")
    )
    STORE.update(data=ticks, signal=signal, lot=(step, tick, floor))
    return [[ORIGIN + d * 86400, *row] for d, row in enumerate(signal)]


def trial(job):
    code, cut, cost, lag = job
    fee, slide = SPEC["成本"][cost]
    summary = []
    trades = []
    days = []
    residuals = []
    for label, first, stop in TIMES:
        a = (timestamp(first) - ORIGIN) // 60
        b = (timestamp(stop) - ORIGIN) // 60
        result = evaluate(
            a,
            b,
            STORE["data"],
            *STORE["lot"],
            STORE["signal"],
            code,
            lag,
            cut,
            fee / 10000.0,
            slide / 10000.0,
            SPEC["资金"],
            SPEC["名义"],
            SPEC["日损"],
        )
        daily, curve, events, dust, sold, left, failed, worst, halted, missing, skipped = result
        head = [*job, label]
        assert len(daily) == (b - a) // 1440
        assert abs(daily[-1, 1] - curve[-1]) < 1.0e-7
        np.testing.assert_allclose(daily[1:, 0], daily[:-1, 1], rtol=0.0, atol=1.0e-7)
        initial = SPEC["资金"]
        nav = np.r_[float(initial), curve]
        draw = 100.0 * np.nanmax(1.0 - nav / np.fmax.accumulate(nav))
        hour = 100.0 * np.nanmin(nav[60:] / nav[:-60] - 1.0)
        gain = daily[:, 1] - daily[:, 0]
        profit = daily[-1, 1] - initial
        assert abs(gain.sum() - profit) < 1.0e-6 and abs(daily[:, 2].sum() - events[:, 5].sum()) < 1.0e-7
        summary.append(
            [
                *head,
                (b - a) // 60,
                daily[-1, 1],
                profit,
                profit * 60 / (b - a),
                sold,
                sold - initial,
                draw,
                hour,
                gain.min(),
                worst,
                halted,
                len(events),
                events[:, 5].sum(),
                daily[:, 4].sum() / 60.0,
                daily[:, 5].max(),
                missing,
                failed,
                left,
                skipped,
            ]
        )
        for i, quantity in enumerate(dust):
            if quantity > 0.0:
                residuals.append([*head, SPEC["标的"][i], quantity, STORE["data"][b - 1, i, 3]])
        for j, row in enumerate(daily):
            days.append([*head, ORIGIN + (a + j * 1440) * 60, *row])
        for r in events:
            at = ORIGIN + int(r[0]) * 60
            trades.append([*head, at, SPEC["标的"][int(r[1])], *r[2:]])
            assert timestamp(first) <= at < timestamp(stop)
    return summary, days, trades, residuals


def main(n):
    started = time.time()
    plans = load()
    jobs = [
        (rule, cut, fee, lag)
        for rule in range(len(SPEC["规则名"]))
        for cut in SPEC["止损"]
        for fee in range(len(SPEC["成本"]))
        for lag in SPEC["延迟"]
        if rule != 11 or cut == 0.04
    ]
    out = {jobs[0]: trial(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(trial, j): j for j in jobs[1:]}
        for f in as_completed(tasks):
            out[tasks[f]] = f.result()
    summaries, days, orders, dust = ([line for j in jobs for line in out[j][i]] for i in range(4))
    header = "方案 止损 高成本 延迟 时段 "
    totals = (
        header
        + "时数 期末 净额 每小时 可卖估值 可估净额 回撤 最差小时 最差日 当日最大亏损 停止天数 成交数 手续费 持仓小时 最高持仓 缺价分钟 卖出推迟 不可卖余额 跳过开仓"
    )
    events = header + "时刻 标的 类型 成交数量 成交价 费用 现金 余额 持仓成本 目标 净值 止损触发分钟 当侧量"
    day = header + "时间 期初 期末 费用 现金 持仓分钟 最高持仓 停止分钟 剩余估值 最大日损"
    registry = {}
    DEST.mkdir(parents=True, exist_ok=True)
    for name, cols, lines in [
        ("profiles", totals, summaries),
        ("history", day, days),
        ("executed", events, orders),
        ("position", header + "合约 数量 参考价", dust),
        ("forecast", "时间 " + " ".join("规则" + str(k) for k in range(12)), plans),
    ]:
        filename = DEST / (name + ".csv")
        assert all(len(row) == len(cols.split()) for row in lines), name
        write_csv(filename, cols.split(), lines)
        registry[filename.name] = digest(filename)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            script=digest(Path(__file__)),
            engine=digest(Path(__file__).with_name("pilot_spot_engine.py")),
            rules=digest(VENUE / "1798423200/intent.json"),
            source=digest(SOURCE / "proof.json"),
            files=registry,
            elapsed=time.time() - started,
        ),
    )
    print("现货独立复算", len(jobs), len(days), len(orders), utc(ORIGIN), time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
