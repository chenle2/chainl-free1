from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from forward_family_context import ROOT as FAMILY
from forward_margin_history import ROOT as PREP
from pilot_boundary_liquidity import SPEC as RULE
from pilot_breadth_exit import settings, shortlist
from pilot_carry_scale import OUTPUT as OLD
from pilot_current_block import OUTPUT as FOUR
from pilot_exit_reserve import config
from pilot_hour_extension import OUTPUT as MARKET
from pilot_rotation_library import DATA, SOURCES, candidate, initialize
from pilot_rotation_library import OUTPUT as LIBRARY
from pressure_audit import HOME, tab
from pressure_forward_rotation import risk_at

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.continuous_cash import run_section
from sim.current_block import aggregate, historical_gate
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import overnight, reconcile
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.rotation_candidates import ranked_slots

OUTPUT = HOME / "calendar-extension-229"
PLAN = OUTPUT.with_suffix(".json")
KEY = "6c29d3d6239324f3cd0ac4a1d7d227aa3ebe0ace1407eeeb1dd0ebddb81defda"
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
    require(
        accepted["terms"] == read(PREP / str(SPEC["上一资料时点"]) / "history.json")["terms"], "合约条款变化"
    )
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
    with np.load(FAMILY / instant / "observations.npz", allow_pickle=False) as frame:
        np.testing.assert_array_equal(names, frame["names"])
        np.testing.assert_array_equal(times, frame["clock"][: len(times)])
        alarms = []
        fresh_prices = frame["last"]
        for i, t in enumerate(frame["clock"]):
            current = fresh_prices[i : i + 25]
            np.testing.assert_array_equal(frame["inputsTime"][i + 24], t - 7200)
            alarms.append(risk_at(t, current)["8"]["flag"])
        require(list(alarms[-1]) == list(accepted["data"]["warnings"]), "风险预警未能复现")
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
        slots = np.array([[0, len(CLOCK)]])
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


def rerun(version, i, e, policy, fraction, held, warm, names, first_day, days):
    a = FIRST + first_day * 24
    end = a + days * 24
    require(end <= len(CLOCK) and (not warm or not first_day), "起点或天数错误")
    active = ~LABELS[version, i][first_day : first_day + days] if policy else np.ones(days, dtype=bool)
    opening = MONEY[e, i, held, fraction] if warm else SPEC["初始"]
    settings = config(e, 0.05, 0, SPEC["退出"])[0]
    settings[3] = fraction
    targets, permitted = ROUTES[version, i, e]
    selected = targets.copy()
    selected[a:end][~active.repeat(24)] = 0
    ledger = np.zeros((days, 23))
    ledger[:, 11] = np.inf
    state = np.array([opening, opening, 0.0, opening, 0.0, opening, opening, 0.0])
    positions = np.zeros((1024, 10))
    origin = (int(CLOCK[a]) + SPEC["时区"]) // 86400
    status, h, minute = overnight(
        PRICES[version][0],
        np.array([[0, end]]),
        *PRICES[version][2:],
        selected,
        permitted,
        settings,
        a,
        end,
        state,
        origin,
        ledger,
        active,
        held,
        positions,
    )
    outcomes = reconcile(ledger, opening, SPEC["日目标"], status == 0)
    key = [version, i, e, policy, fraction, held, warm]
    records = []
    for row in positions[positions[:, 0] > 0]:
        records.append([*key, int(row[0]), names[int(row[1])], *row[2:]])
    if not status:
        require(
            abs(positions[:, 4].sum() - ledger[:, 3].sum()) < 1e-7
            and abs(positions[:, 5].sum() - ledger[:, 2].sum()) < 1e-7,
            "执行费用无法还原",
        )
        require(abs(state[0] - opening - ledger[:, 13].sum()) < 1e-6, "近期结算余额不同")
    net = state[0] - opening if not status else None
    values = [
        *key,
        opening,
        status,
        int(CLOCK[h] + minute * 60) if status else None,
        net,
        net / (days * 24) if not status else None,
        state[0] if not status else None,
        100 * state[4] if not status else None,
        int(ledger[:, 5].sum()),
        ledger[:, 3].sum(),
        ledger[:, 4].sum(),
        int((~active).sum()),
        *outcomes,
    ]
    return values, records, ledger


def matched(jobs, output, control, names):
    bound = SPEC["先前终点"] - 600
    with np.load(FOUR / "ledger.npz", allow_pickle=False) as check:
        np.testing.assert_array_equal(check["time"], CLOCK[:-24])
        np.testing.assert_array_equal(check["names"], names)
        np.testing.assert_array_equal(check["jobs"], np.array(jobs))
        for (v, i, e), choice in ROUTES.items():
            np.testing.assert_array_equal(check[f"{v}-{i}-{e}"], choice[0][:-24])
            np.testing.assert_array_equal(check[f"policy-{v}-{i}"], LABELS[v, i][:-1])
        np.testing.assert_array_equal(check["days"], np.stack([z[2] for z in control]))
    for recent, previous in zip(output, control, strict=True):
        before = [r for r in previous[1] if r[7] < bound]
        current = [r for r in recent[1] if r[7] < bound]
        require(before == current, "新增时段提前影响旧有成交")
        np.testing.assert_array_equal(previous[2][:-1], recent[2][:-2])
    return sum(len(z[1]) for z in control)


def main():
    start = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "核对来源变化",
    )
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/current_block.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "历史结果发生变化",
        )
        return
    diff, names = build_market()
    print("合约单位差异", len(diff), diff, flush=True)
    paths = reference()
    keys = {
        (env, idx, mode, f)
        for env in SPEC["环境"]
        for idx in range(len(SPEC["策略"]))
        for mode in SPEC["隔夜"]
        for f in SPEC["复投"]
    }
    require(set(MONEY) == keys, "可承接账户与已登记的情景集合不符")
    jobs = [
        (v, i, e, policy, f, h, start)
        for v, i, e in ROUTES
        for policy in (0, 1)
        for f in SPEC["复投"]
        for h in SPEC["隔夜"]
        for start in (0, 1)
        if policy or not start
    ]
    output = [rerun(*job, names, 0, DAYS) for job in jobs]
    control = [rerun(*job, names, 0, DAYS - 1) for job in jobs]
    previous = matched(jobs, output, control, names)
    last = [rerun(*job, names, DAYS - 1, 1) for job in jobs if not job[-1]]
    require(all(r[0][7] == SPEC["初始"] for r in last), "独立重启额有误")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    head = ["规则版本", "候选", "环境", "暂停策略", "复投", "隔夜", "承接"]
    labels = [
        "期初",
        "状态",
        "失败秒",
        "净额",
        "每小时",
        "期末",
        "回撤",
        "开仓",
        "手续费",
        "资金费",
        "暂停天数",
        "同时达标",
        "最长连续",
        "严格通过",
        "隔夜天数",
        "最差净值日",
        "仅现金达标",
    ]
    require(all(len(row) == len(head) + len(labels) for row, _, _ in output), "汇总字段错误")
    write_csv(
        OUTPUT / "terms.csv",
        ["合约", "前步长", "前起量", "前金额", "后步长", "后起量", "后金额", "前价位", "后价位"],
        diff,
    )
    write_csv(
        OUTPUT / "reference.csv",
        ["规则版本", "候选", "环境", "日期", "状态", "失败秒", "开仓", "日净额"],
        paths,
    )
    write_csv(OUTPUT / "accounts.csv", head + labels, [v[0] for v in output])
    write_csv(
        OUTPUT / "fills.csv",
        head + ["时间", "标的", "数量", "价格", "手续费", "毛额", "原因", "余额", "余量", "成本"],
        [r for v in output for r in v[1]],
    )
    write_csv(OUTPUT / "last.csv", head + labels, [v[0] for v in last])
    write_csv(
        OUTPUT / "restart-fills.csv",
        head + ["时间", "标的", "数量", "价格", "手续费", "毛额", "原因", "余额", "余量", "成本"],
        [r for v in last for r in v[1]],
    )
    np.savez_compressed(
        OUTPUT / "restart.npz", jobs=np.array([z[0][:7] for z in last]), days=np.stack([z[2] for z in last])
    )
    metadata = {f"{v}-{i}-{e}": x[0] for (v, i, e), x in ROUTES.items()}
    np.savez_compressed(
        OUTPUT / "ledger.npz",
        jobs=np.array(jobs),
        days=np.stack([v[2] for v in output]),
        time=CLOCK,
        names=names,
        **metadata,
        **{f"policy-{v}-{i}": p for (v, i), p in LABELS.items()},
    )
    files = {
        k: digest(OUTPUT / k)
        for k in (
            "accounts.csv",
            "terms.csv",
            "fills.csv",
            "reference.csv",
            "ledger.npz",
            "last.csv",
            "restart-fills.csv",
            "restart.npz",
        )
    }
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "paths": len(jobs),
            "restarts": len(last),
            "earlyFills": previous,
            "elapsed": time.monotonic() - start,
        },
    )
    print("五日对照、昨日重启、前四天原始成交", len(jobs), len(last), previous, time.monotonic() - start)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数无效")
    main()
