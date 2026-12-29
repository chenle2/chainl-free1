from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_allocation_feedback import fit
from pilot_breadth_exit import DATA, MEASURES, YEARS, portion
from pilot_carry_window import checks
from pilot_stop_exposure import OUTPUT as PRIOR
from pilot_stop_exposure import SPEC as DESIGN
from pilot_stop_exposure import make_schedules, replay
from pilot_time_coverage import prepare_all, simulation
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.realized_days import calendar_days, cash_history, score
from sim.regime_observation import digest

OUTPUT = HOME / "daily-cash-167"
PLAN = OUTPUT.with_suffix(".json")
KEY = "4773be6b66e46c60c5670cfd01d06c4f9880d19fedf22e8879443a1115d15bda"
SPEC = read(PLAN)["design"]
EXPECTED = {}


def audit(current, cfg, initial):
    values = {}
    for key in YEARS[1:]:
        args = portion(key, 0, 12)
        item = current[key]
        origin = initial if key[0] == 2023 else current[key[0] - 1, 0].end[0]
        settled = cash_history(
            args[0], args[3], args[5], item.trades, origin, cfg[3] / 10000, cfg[4] / 10000, 1.0
        )
        require(abs(item.end[0] - settled[-1, 9]) < 1e-6, "现金期末不一致")
        np.testing.assert_allclose(settled[:, 2:4].sum(0), item.stats[6:8], atol=1e-6, rtol=0)
        require(int(settled[:, 4].sum()) == int(item.stats[4]), "开仓数不一致")
        values[key] = settled
    return values


def batch(job):
    size, delay, stress, wait = job
    cfg, _, features = simulation((2.0, delay, stress, wait))
    policy = make_schedules(features)
    rows, curves, labels = [], [], []
    initial = SPEC["初始"]
    for cut in DESIGN["距离"]:
        cfg[5] = cut
        for arm in range(3):
            current = replay(size, cfg, policy, arm)
            balances = audit(current, cfg, initial)
            for alt in (0, 1):
                identity = (*job, arm, cut, alt)
                keys = (*YEARS[1:4], (2026, alt))
                clock = np.concatenate([DATA[k].clock for k in keys])
                net = np.concatenate([current[k].pnl.sum(1) for k in keys])
                ledger = np.concatenate([balances[k] for k in keys])
                actual, prior_days = EXPECTED[identity]
                np.testing.assert_allclose(net.reshape(-1, 24).sum(1), prior_days, atol=1e-6, rtol=0)
                require(
                    abs(net.sum() - actual) < 1e-6 and abs(ledger[:, 0].sum() - actual) < 1e-6, "现金总额不符"
                )
                day, book = calendar_days(clock, ledger, net, SPEC["时区"])
                curves.append(book)
                for pressure in SPEC["压力比例"]:
                    stats = score(day, book, SPEC["目标日净额"], SPEC["日数"], pressure, SPEC["时区"])
                    if not labels:
                        labels = list(stats)
                    rows.append(
                        [
                            len(curves) - 1,
                            *identity,
                            pressure,
                            actual,
                            float(ledger[:, 6].min()),
                            *stats.values(),
                        ]
                    )
    return rows, np.stack(curves), labels, day


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/realized_days.py"))}
    output = OUTPUT / "proof.json"
    if output.is_file():
        saved = read(output)
        require(all(saved[k] == v for k, v in meta.items()), "已存程序变化")
        require(all(digest(OUTPUT / k) == v for k, v in saved["files"].items()), "已存账本变化")
        print("已核对", OUTPUT)
        return
    old = tab(PRIOR / "profiles.csv")
    with np.load(PRIOR / "daily.npz", allow_pickle=False) as archive:
        original = archive["pnl"]
    for r, path in zip(old.itertuples(), original, strict=True):
        EXPECTED[r.规模, r.入场, r.高费, r.退出, r.策略, r.止损距离, r.名单] = r.净收益, path
    require(len(EXPECTED) == 1152, "四年基准不完整")
    prepare_all()
    checks()
    fit()
    jobs = [(float(s), d, *env) for s in DESIGN["规模"] for d in DESIGN["时点"] for env in DESIGN["费用"]]
    args = portion((2023, 0), 0, 12)
    cash_history(
        args[0][:1],
        args[3][:1],
        args[5][:1],
        np.empty((0, 15)),
        80.0,
        MEASURES["commission"] / 10000,
        0.0,
        1.0,
    )
    print("成交准备", len(jobs), time.monotonic() - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    headers = [
        "路径",
        "规模",
        "入场",
        "高费",
        "保护延迟",
        "策略",
        "止损距离",
        "名单",
        "维护率",
        "全程净额",
        "最低保证金比率",
        *data[0][2],
    ]
    rows = []
    offset = 0
    for entries, paths, labels, days in data:
        require(labels == data[0][2] and np.array_equal(days, data[0][3]), "时间轴差异")
        rows.extend([[r[0] + offset, *r[1:]] for r in entries])
        offset += len(paths)
    require(offset == len(EXPECTED) and all(len(h) == len(headers) for h in rows), "表格列数错误")
    write_csv(OUTPUT / "profiles.csv", headers, rows)
    np.savez_compressed(OUTPUT / "days.npz", days=data[0][3], cash=np.concatenate([d[1] for d in data]))
    fields = [
        "已实现净收益",
        "平仓毛收益",
        "手续费",
        "资金费支出",
        "开仓次数",
        "平仓次数",
        "权益变化",
        "期末现金",
        "最小保证金比率",
        "风险无价分钟数",
        "期末持仓数",
    ]
    files = {f: digest(OUTPUT / f) for f in ("profiles.csv", "days.npz")}
    frozen(
        output,
        {
            **meta,
            "files": files,
            "fields": fields,
            "elapsed": time.monotonic() - t,
            "paths": offset,
            "days": len(data[0][3]),
        },
    )
    print("按日核验完成", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
