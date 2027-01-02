from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from forward_margin_history import ROOT as PREP
from pilot_boundary_liquidity import SPEC as RULE
from pilot_bounded_exits import MODES
from pilot_breadth_exit import settings, shortlist
from pilot_calendar_extension import OUTPUT as ORIGINAL
from pilot_carry_scale import OUTPUT as OLD
from pilot_exit_reserve import config
from pilot_extended_signals import OUTPUT as EXT
from pilot_rotation_library import DATA, SOURCES, candidate, initialize
from pilot_rotation_library import OUTPUT as LIBRARY
from pilot_signal_refresh import SPEC as RISK
from pilot_year_end_market import OUTPUT as MARKET
from pressure_audit import HOME, tab
from pressure_forward_rotation import risk_at

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.continuous_cash import run_section
from sim.current_block import aggregate, historical_gate
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.risk_paths import HEAD, Route, calendar, replay, summary
from sim.rotation_candidates import ranked_slots
from sim.signal_refresh import change_at, guard, movement

OUTPUT = HOME / "forward-calendar-247"
PLAN = OUTPUT.with_suffix(".json")
KEY = "673f32459bd7805b6c2f7e927f443b6c8b6a96a7dc26812081894d1332453ad0"
SPEC = read(PLAN)["design"]
BEGIN = SPEC["起点"]
BORDER = SPEC["拼接"]
END = SPEC["终点"]
CLOCK = np.arange(BEGIN - 24 * 3600, END, 3600)
PRICES = {}
ROUTES = {}
MONEY = {}
SIGNALS = {}
LABELS = {}
FIRST = 24
DAYS = SPEC["天数"]
HOURS = DAYS * 24


def build_market():
    initialize()
    key = (2026, 0)
    stored = SOURCES[key]
    names = DATA[key].symbols[-1]
    instant = str(SPEC["资料时点"])
    accepted = read(PREP / instant / "history.json")
    require(accepted["terms"] == read(EXT / "terms.json")["terms"], "合约条款变化")
    with np.load(MARKET / "minutes.npz", allow_pickle=False) as fresh:
        samples = fresh["time"]
        np.testing.assert_array_equal(names, fresh["names"])
        cut = (samples >= BORDER) & (samples < END)
        np.testing.assert_array_equal(samples[cut], np.arange(BORDER, END, 60))
        times = np.arange(BORDER, END, 3600)
        events = [
            (r.合约, int(r.毫秒), float(r.费率), float(r.标记))
            for r in tab(MARKET / "rates.csv").itertuples()
            if r.毫秒 < END * 1000
        ]
        tape, mark, limits, market = aggregate(
            times, names, fresh["tape"][cut], fresh["mark"][cut], events, accepted["terms"]
        )
    length = int(np.searchsorted(CLOCK, BORDER))
    np.testing.assert_array_equal(CLOCK[:length], stored[0][-length:])
    np.testing.assert_array_equal(DATA[key].symbols[-length:], np.tile(names, (length, 1)))
    with np.load(EXT / "observations.npz", allow_pickle=False) as frame:
        np.testing.assert_array_equal(names, frame["names"])
        np.testing.assert_array_equal(times, frame["clock"][: len(times)])
        alarms = []
        fresh_prices = frame["last"]
        for i, t in enumerate(frame["clock"]):
            current = fresh_prices[i : i + 25]
            np.testing.assert_array_equal(frame["inputsTime"][i + 24], t - 7200)
            alarms.append(risk_at(t, current)["8"]["flag"])
        idx = int(np.searchsorted(frame["clock"], SPEC["资料时点"]))
        require(list(alarms[idx]) == list(accepted["data"]["warnings"]), "风险预警未能复现")
        for n, kind in enumerate(("expansion", "persistent")):
            SIGNALS[n] = frame[kind][: len(times)]
    tick_before = stored[3][-1, :, 4]
    tick_now = market[0, :, 4]
    diff = np.any(abs(stored[2][-1] - limits) > 1e-10, axis=0) | (abs(tick_before - tick_now) > 1e-10)
    differences = [
        [str(names[i]), *stored[2][-1, :, i], *limits[:, i], tick_before[i], tick_now[i]]
        for i in np.flatnonzero(diff)
    ]
    history_tape = np.concatenate([stored[4][-length:], tape])
    history_mark = np.concatenate([stored[5][-length:], mark])
    for old in range(2 if differences else 1):
        combined = np.concatenate([stored[3][-length:], market])
        lots = np.array([stored[2][-1] if old else limits])
        if old:
            combined[length:, :, 4] = tick_before
        np.testing.assert_allclose(stored[2][-1, :, ~diff], limits[:, ~diff].T, atol=1e-10, rtol=0)
        roll = int(np.searchsorted(CLOCK, SPEC["换月"]))
        slots = np.array([[0, roll], [roll, len(CLOCK)]])
        lots = np.repeat(lots, 2, axis=0)
        PRICES[old] = (CLOCK, slots, lots, combined, history_tape, history_mark)
        symbols = np.tile(names, (len(CLOCK), 1))
        for i, (family, method) in enumerate(SPEC["策略"]):
            signals = SIGNALS[i]
            for e in SPEC["环境"]:
                formal = config(e, SPEC["维持率"], 0, SPEC["退出"])[0]
                raw = candidate(key, (family, method), e)
                earlier = raw[-length:]
                if differences and not old:
                    used = np.unique(abs(earlier[FIRST:][earlier[FIRST:] != 0])) - 1
                    require(not diff[used].any(), "历史持仓对应的交易单位变化，暂时隔离")
                blocked = np.asarray(alarms[: len(times)], dtype=float)
                guard = settings((2, 24, int(formal[8]), 0, 1))
                chosen = shortlist(
                    np.array([[0, len(times)]]),
                    lots[-1:],
                    combined[length:],
                    tape,
                    mark,
                    signals,
                    blocked,
                    np.array([np.argsort(names, kind="stable")]),
                    guard,
                )
                later = ranked_slots(signals, symbols[length:], np.array([[0, len(times)]]), chosen)
                selected = np.concatenate([earlier, later])
                profile = predicted_depth(CLOCK, slots, history_tape, symbols, lots, selected, RULE)
                result = boundary_plan(selected, np.ones_like(combined[:, :, 0]), profile, 96.0, 5)
                ROUTES[old, i, e] = result[:2]
    return differences, names


def reference():
    known = {}
    with (
        np.load(LIBRARY / "days.npz", allow_pickle=False) as d,
        np.load(LIBRARY / "targets.npz", allow_pickle=False) as t,
    ):
        require(int(t["series"][-1]) + 86400 == BEGIN, "历史参考尚未续接")
        ledger = d["ledger"]
        status = d["status"]
        for i, policy in enumerate(SPEC["策略"]):
            row = int(np.flatnonzero((t["jobs"] == policy).all(1))[0])
            known[i] = (ledger[row, 1, 0, 0, :, 13], status[row, 1, 0, 0] == 0)
    traces = []
    for (version, i, e), selection in ROUTES.items():
        cfg = config(e, 0.05, 0, 10.1)[0]
        recent = []
        ok = []
        for n in range(DAYS):
            a = FIRST + 24 * n
            values = np.zeros((1, 17))
            values[0, 11] = np.inf
            state = np.array([80.0, 80.0, 0.0, 80.0, 0.0])
            origin = (CLOCK[a] + 28800) // 86400
            code, h, m = run_section(
                *PRICES[version], *selection, cfg, a, a + 24, state, origin, values, 1, 4.0
            )
            recent.append(values[0, 13] if not code else np.nan)
            ok.append(not code)
            traces.append(
                [
                    version,
                    i,
                    e,
                    int(CLOCK[a]),
                    code,
                    int(CLOCK[h] + 60 * m) if code else None,
                    values[0, 5],
                    recent[-1] if not code else None,
                ]
            )
        if e == 1:
            past, valid = known[i]
            LABELS[version, i] = historical_gate(past, np.array(recent), valid, np.array(ok), [30, 90], 1)
    for r in tab(OLD / "accounts.csv").itertuples():
        if (
            r.维护率 == 0.05
            and r.剔除 == 0
            and r.名单 == 0
            and r.起始月 == "全程"
            and r.杠杆 == 2
            and r.止盈触发 == 10.1
            and r.复投 in SPEC["复投"]
            and r.状态 == 0
        ):
            MONEY[r.环境, r.候选, r.隔夜规则, r.复投] = r.已结余额
    return traces


def run_fresh(candidate, profile, e, begin, count):
    k, rule, fraction, _, profit, protect, loss = MODES[profile]
    cfg = config(e, 0.05, 0, profit)[0]
    cfg[3] = fraction
    cfg[6] = protect
    cfg[7] = loss
    a = FIRST + begin * 24
    b = a + count * 24
    clock, intervals, lots, price, tape, marks = PRICES[0]
    ranges = np.clip(intervals - a, 0, b - a)
    valid = ranges[:, 1] > ranges[:, 0]
    sample = (clock[a:b], ranges[valid], lots[valid], price[a:b], tape[a:b], marks[a:b])
    active = ~LABELS[0, candidate][begin : begin + count]
    chosen, permit = ROUTES[0, candidate, e]
    targets = chosen[a:b].copy()
    targets[~active.repeat(24)] = 0
    base = Route(targets, permit[a:b], calendar(count, cfg), active)
    gate = RISK["门槛"][rule]
    values = change_at(marks[a:b], RISK["信号"], int(cfg[8]), gate[-1])
    route, masked, _events = guard(base, values, movement(values, RISK["样本"]), gate, RISK["样本"])
    result = replay(route, [sample], cfg, 0, count, True)
    stats = summary(*result[:4], route.calendar, cfg, 10)
    full = int(candidate == 1 and (k < 0 or active.all()))
    return [full, int((~active).sum()), int(masked.sum()), *stats], result[2], result[4]


def main():
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    receipt = OUTPUT / "proof.json"
    if receipt.exists():
        old = read(receipt)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "输出变化",
        )
        return
    diff, names = build_market()
    require(
        not diff and len(CLOCK) == 24 + 8 * 24 and CLOCK[FIRST + 120] == SPEC["独立起点"], "核查合约或区间"
    )
    previous = reference()
    with np.load(ORIGINAL / "ledger.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["time"], CLOCK[: FIRST + 120])
        np.testing.assert_array_equal(f["names"], names)
        for (v, i, e), routes in ROUTES.items():
            np.testing.assert_array_equal(f[f"{v}-{i}-{e}"], routes[0][: FIRST + 120])
            np.testing.assert_array_equal(f[f"policy-{v}-{i}"], LABELS[v, i][:5])
        old = {tuple(key): day for key, day in zip(f["jobs"], f["days"], strict=True)}
    rows = []
    ledger = {}
    fills = []
    selected = {}
    for i in (0, 1):
        selected[f"active-{i}"] = ~LABELS[0, i]
        for e in SPEC["环境"]:
            selected[f"route-{i}-{e}"] = ROUTES[0, i, e][0]
            _stats, days, _ = run_fresh(i, 0, e, 0, 5)
            np.testing.assert_allclose(days[:, :23], old[0, i, e, 1, 0.25, 2, 0], atol=1e-6, rtol=0)
            for n in SPEC["比较"]:
                for first, count in ((0, 8), (5, 3)):
                    result, values, logs = run_fresh(i, n, e, first, count)
                    prefix = [i, e, n, count]
                    rows.append(prefix + result)
                    ledger["-".join(map(str, prefix))] = values
                    for record in logs:
                        fills.append([*prefix, int(record[0]), names[int(record[1])], *record[2:10]])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = ["基础", "环境", "编号", "跨度"]
    write_csv(OUTPUT / "accounts.csv", header + ["完整方案", "暂停天数", "预警时点"] + HEAD, rows)
    write_csv(
        OUTPUT / "trades.csv",
        header + ["开仓或退出", "合约", "数量", "价格", "费用", "毛额", "原因", "余额", "余量", "成本"],
        fills,
    )
    write_csv(
        OUTPUT / "reference.csv",
        ["规则", "候选", "环境", "日期", "状态", "失败秒", "开仓", "日净额"],
        previous,
    )
    np.savez_compressed(OUTPUT / "days.npz", **ledger)
    np.savez_compressed(OUTPUT / "input.npz", clock=CLOCK, names=names, **selected)
    files = {
        k: digest(OUTPUT / k)
        for k in ("accounts.csv", "trades.csv", "reference.csv", "days.npz", "input.npz")
    }
    frozen(receipt, {**meta, "files": files, "checked": 4, "elapsed": time.monotonic() - t})
    print("完成", len(rows), len(fills), time.monotonic() - t)


if __name__ == "__main__":
    main()
