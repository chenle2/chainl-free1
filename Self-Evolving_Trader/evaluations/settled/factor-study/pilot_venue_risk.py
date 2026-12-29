from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import (
    DATA,
    MEASURES,
    YEARS,
    configure,
    execute,
    portion,
    settings,
    simulate,
    summarize,
)
from pilot_delay_attribution import OUTPUT as PREVIOUS
from pilot_delay_attribution import losses, risk_tables
from pilot_minimum_orders import matched
from pilot_monthly_feedback import FORECAST, prepare, publish
from pilot_venue_history import KEY, OUTPUT, PLAN, SPEC, calendar, mapping
from pressure_audit import tab

from sim.feedback import require
from sim.group_ledger import read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.venue_context import adjust, available_days, spot_coverage

ENVIRONMENT = {}
CHECK = {}


def context():
    root = OUTPUT / "public"
    receipt = read(root / "proof.json")
    require(receipt["plan"] == KEY, "日线方案不一致")
    require(receipt["source"] == digest(Path(__file__).with_name("pilot_venue_history.py")), "行情程序变化")
    require(all(digest(root / f) == h for f, h in receipt["files"].items()), "公开行情文件变化")
    sources = {}
    for symbol, requested in calendar().items():
        value = read(root / (symbol + ".json"))
        require(value["name"] == symbol and value["market"] == mapping(symbol), "币种代码不一致")
        require(set(value["days"]) <= requested and symbol + ".json" in receipt["files"], "行情日期不一致")
        sources[symbol] = value
    rows = []
    for key in YEARS[1:]:
        market = DATA[key]
        args = portion(key, 0, 12)
        counts = np.zeros_like(args[6], dtype=np.int32)
        spot = spot_coverage(args[8], args[1], SPEC["现货小时"])
        for month, (a, b) in enumerate(args[1]):
            times = market.clock[a:b]
            for j, name in enumerate(market.symbols[a]):
                value = sources[name]
                known = value["days"]
                days = available_days(times, known, SPEC["窗口"], SPEC["延迟日"])
                counts[a:b, j] = days
                for h in range(0, len(times), 24):
                    t = int(times[h])
                    stop = t // 86400 * 86400 - SPEC["延迟日"] * 86400
                    check = [v for v in known if stop - SPEC["窗口"] * 86400 <= v < stop]
                    require(len(check) == days[h], "查询使用了未来数据")
                    status = "未映射" if value["market"] is None else "确认" if check else "未知"
                    rows.append(
                        [
                            *key,
                            month + 1,
                            t,
                            name,
                            status,
                            days[h],
                            max(check) if check else None,
                            spot[a + h, j],
                        ]
                    )
        ENVIRONMENT[key] = counts, spot
    return rows


def trial(key, mode, job, state, cfg, ref, features):
    args = portion(key, 0, 12)
    estimate = FORECAST[key, SPEC["训练期"], "原"]
    counts, spot = ENVIRONMENT[key]
    scale = adjust(args[6], estimate, counts, spot, args[0], job[0], mode, SPEC["覆盖"], SPEC["现货最少"])
    targets = features[key][1] != 0
    changes = int(((scale != 1.0) & targets & (features[key][0].direction == 0)).sum())
    current = execute(key, job, state, args, cfg, scale, changes)
    current.stats = np.r_[
        current.stats,
        ((current.orders != 0) & (ref.orders == 0)).sum(),
        ((current.orders == 0) & (ref.orders != 0)).sum(),
        (abs(current.orders - ref.orders) > 1e-7).sum(),
    ]
    return current


def batch(job):
    size, delay, stress, wait = job
    cfg = settings((2, 24, delay, stress, wait))
    cfg[3] = 7.5 if stress else MEASURES["commission"]
    cfg[4] = MEASURES["increment"] + (8.0 if stress else 0)
    features = {}
    ref = simulate(job, cfg, 0, 0, {}, features)
    rows, assets, daily, pairs, episodes, orders = [], [], [], [], [], []
    for mode in range(len(SPEC["规则"])):
        current = {(2022, 0): ref[2022, 0]}
        for key in YEARS[1:]:
            if mode == 0:
                current[key] = ref[key]
                continue
            year = key[0]
            state = (SPEC["资金"], -1, SPEC["资金"], False) if year == 2023 else current[year - 1, 0].end
            current[key] = trial(key, mode, job, state, cfg, ref[key], features)
        if mode in (1, 2, 3):
            pairs.extend(r for r in matched(1440 + mode, job, ref, current) if r[5] != 2022)
        for alt in (0, 1):
            keys = ((2023, 0), (2024, 0), (2025, 0), (2026, alt))
            row, items, days = summarize(job, SPEC["覆盖"], mode, 2023, alt, current, ref)
            check = mode
            if mode == 10:
                check = 1
            if mode <= 1 or mode == 10:
                compare = 1.0 if mode == 10 else size
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13]],
                    CHECK[compare, delay, stress, wait, check, alt],
                    atol=1e-6,
                    rtol=0,
                )
            rows.append([*row, *[float((current[k].pnl - ref[k].pnl).sum()) for k in keys]])
            daily.append(days)
            assets.extend(items)
            report, fills = losses(current, cfg, alt, keys, job, mode, SPEC["日损"])
            episodes.extend(report)
            orders.extend(fills)
    return rows, assets, np.stack(daily), pairs, episodes, orders


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/venue_context.py")),
        "public": digest(OUTPUT / "public/proof.json"),
    }
    target = OUTPUT / "proof.json"
    if target.exists():
        proof = read(target)
        require(all(proof[k] == v for k, v in meta.items()), "归档版本变化")
        require(
            all(digest(OUTPUT / k) == h for k, h in (proof["files"] | proof["risk"]).items()), "归档文件变化"
        )
        print("已验证归档", OUTPUT)
        return
    for row in tab(PREVIOUS / "profiles.csv").itertuples():
        if row.规则 in (0, 1):
            CHECK[row.规模, row.入场, row.高费, row.退出, row.规则, row.名单] = (
                row.净收益,
                row.回撤,
                row.日损,
                row.开仓,
            )
    configure()
    prepare()
    records = context()
    path = OUTPUT / "coverage.csv"
    write_csv(path, ["年份", "名单", "月份", "日初", "合约", "记录", "天数", "最后日期", "现货小时"], records)
    jobs = [(float(s), *env) for s in SPEC["规模"] for env in SPEC["环境"]]
    print("跨市场日期", len(records), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    risk = risk_tables(OUTPUT, data)
    risk[path.name] = digest(path)
    publish(OUTPUT, data, {**meta, "risk": risk, "elapsed": time.monotonic() - start}, "覆盖")
    print("交易场所复核", time.monotonic() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
