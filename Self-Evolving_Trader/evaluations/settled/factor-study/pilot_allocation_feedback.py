from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import DATA, YEARS, execute, portion
from pilot_carry_window import OUTPUT as PRIOR
from pilot_carry_window import checks
from pilot_minimum_orders import matched
from pilot_monthly_feedback import FORECAST, publish
from pilot_time_coverage import prepare_all, report, risk_files, simulation
from pilot_venue_risk import ENVIRONMENT
from pressure_audit import HOME, tab

from sim.carry_window import screen
from sim.feedback import require
from sim.group_ledger import read
from sim.monthly_policies import policy_book
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "allocation-feedback-149"
PLAN = OUTPUT.with_suffix(".json")
KEY = "b6b00ef80c83bb40a04e3c419c8b591ec98b69e9d4b7eb0c284189992f4e3919"
SPEC = read(PLAN)["design"]
PICKS = {}
CONTROL = {}
PERIODS = [(0, 0), (1, 0), (2, 0)] + [(mode, n) for mode in range(3, len(SPEC["规则"])) for n in SPEC["窗口"]]


def fit():
    profiles = tab(PRIOR / "profiles.csv")
    with np.load(PRIOR / "daily.npz", allow_pickle=False) as saved:
        values = saved["pnl"]
    require(len(values) == len(profiles), "影子策略账户与收益行数不同")
    np.testing.assert_allclose(values.sum(axis=1), profiles.净收益, atol=1e-6, rtol=0)
    entries = {}
    for i, row in enumerate(profiles.itertuples()):
        if row.规则 not in SPEC["政策"]:
            continue
        k = row.规模, row.入场, row.高费, row.退出, row.规则, row.名单
        entries[k] = values[i]
        CONTROL[k] = row.净收益, row.回撤, row.日损, row.开仓
    starts = int(DATA[2023, 0].clock[0])
    logs = []
    for size in SPEC["规模"]:
        for alt in (0, 1):
            paths = np.stack(
                [
                    np.stack(
                        [entries[size, m, c, w, policy, alt] for m in SPEC["时点"] for c, w in SPEC["费用"]]
                    )
                    for policy in SPEC["政策"]
                ]
            )
            date = []
            for y in range(2023, 2027):
                src = DATA[y, alt if y == 2026 else 0]
                date.extend(int((src.clock[a] - starts) // 86400) for a, _ in src.spans)
            for mode, n in PERIODS:
                if mode < 3:
                    chosen = np.full(48, mode)
                else:
                    chosen, detail = policy_book(paths, date, n, SPEC["延迟日"], mode)
                    for month, row in enumerate(detail):
                        logs.append(
                            [
                                size,
                                alt,
                                n,
                                mode,
                                month + 1,
                                starts + row[0] * 86400,
                                *(None if v is None else starts + v * 86400 for v in row[1:3]),
                                *row[3:],
                            ]
                        )
                    for i in (5, 17, 29, 42, 47):
                        check, _ = policy_book(paths[:, :, : date[i]], date[: i + 1], n, SPEC["延迟日"], mode)
                        np.testing.assert_array_equal(check, chosen[: i + 1])
                if alt:
                    np.testing.assert_array_equal(chosen[:37], PICKS[size, 0, mode, n][:37])
                PICKS[size, alt, mode, n] = chosen
    return logs


def menus(key, size, features):
    args = portion(key, 0, 12)
    options = [(args[6], np.ones_like(args[6]))]
    for rule in SPEC["政策"][1:]:
        options.append(
            screen(
                args[6],
                features[1],
                FORECAST[key, SPEC["训练期"], "原"],
                args[0],
                *ENVIRONMENT[key],
                size,
                rule,
                SPEC["时长"],
                SPEC["覆盖"],
                SPEC["现货最少"],
            )
        )
    return options


def allocation(job, cfg, base, features, menu, mode, n):
    output = {(2022, 0): base[2022, 0]}
    for key in YEARS[1:]:
        y, alt = key
        state = (SPEC["资金"], -1, SPEC["资金"], False) if y == 2023 else output[y - 1, 0].end
        args = list(portion(key, 0, 12))
        old = args[6]
        revised = np.empty_like(old)
        sizes = np.empty_like(old)
        sequence = PICKS[job[0], alt, mode, n]
        for i, (a, b) in enumerate(args[1]):
            arm = sequence[(y - 2023) * 12 + i]
            target, scale = menu[key][arm]
            revised[a:b] = target[a:b]
            sizes[a:b] = scale[a:b]
        args[6] = revised
        held, selected = features[key]
        changes = int(
            (
                (((sizes != 1) & (held.direction == 0)) | ((old != revised) & (held.direction != 0)))
                & (selected != 0)
            ).sum()
        )
        item = execute(key, job, state, args, cfg, sizes, changes)
        original = base[key].orders
        item.stats = np.r_[
            item.stats,
            ((item.orders != 0) & (original == 0)).sum(),
            ((item.orders == 0) & (original != 0)).sum(),
            (abs(item.orders - original) > 1e-7).sum(),
        ]
        output[key] = item
    return output


def batch(job):
    cfg, base, features = simulation(job)
    menu = {k: menus(k, job[0], features[k]) for k in YEARS[1:]}
    rows, assets, daily, pairs, episodes, orders = [], [], [], [], [], []
    for mode, n in PERIODS:
        current = allocation(job, cfg, base, features, menu, mode, n) if mode else base
        if mode == SPEC["主规则"] and n == SPEC["主窗口"] and job[0] in (1, 2):
            pairs.extend(r for r in matched(149, job, base, current) if r[5] != 2022)
        records = report(job, cfg, base, current, mode, n, SPEC["日损"])
        if mode < 3:
            for alt, row in enumerate(records[0]):
                np.testing.assert_allclose(
                    [row[9], row[11], row[12], row[13]], CONTROL[(*job, mode, alt)], atol=1e-6, rtol=0
                )
        for items, part in zip((rows, assets, daily, episodes, orders), records, strict=True):
            items.extend(part)
    return rows, assets, np.stack(daily), pairs, episodes, orders


def main(workers):
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "影子账户输入变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/monthly_policies.py"))}
    output = OUTPUT / "proof.json"
    if output.exists():
        proof = read(output)
        require(all(proof[k] == v for k, v in meta.items()), "程序版本变化")
        require(
            all(digest(OUTPUT / f) == v for f, v in (proof["files"] | proof["risk"]).items()), "执行归档变化"
        )
        print("已核验", OUTPUT)
        return
    prepare_all()
    checks()
    decisions = fit()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    choice = OUTPUT / "choices.csv"
    fields = [
        "规模",
        "名单",
        "窗口",
        "规则",
        "月序",
        "月初",
        "学习开始",
        "学习截至",
        "原版",
        "暂停新增",
        "提前平仓",
        "提前暂停",
        "采用",
    ]
    require(all(len(row) == len(fields) for row in decisions), "决策字段数不同")
    write_csv(choice, fields, decisions)
    jobs = [(float(s), t, *env) for s in SPEC["规模"] for t in SPEC["时点"] for env in SPEC["费用"]]
    print("月初决策核对", len(decisions), time.monotonic() - start, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        data = list(pool.map(batch, jobs))
    risk = risk_files(OUTPUT, data, "窗口")
    risk[choice.name] = digest(choice)
    publish(OUTPUT, data, {**meta, "elapsed": time.monotonic() - start, "risk": risk}, "窗口")
    print("择时复核", len(jobs), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
