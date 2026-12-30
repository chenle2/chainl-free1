from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from pilot_calendar_extension import (
    CLOCK,
    DAYS,
    FIRST,
    LABELS,
    PRICES,
    ROUTES,
    build_market,
    config,
    reference,
)
from pilot_calendar_extension import OUTPUT as PRIOR
from pilot_conditional_fills import fresh, indexes
from pilot_reentry_budget import SPEC as OLD
from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.rate_audit import write_csv
from sim.reentry_budget import budget_session
from sim.regime_observation import digest

OUTPUT = HOME / "capped-reentry-232"
PLAN = OUTPUT.with_suffix(".json")
KEY = "d524c573a7360154618585ccbbd057fc95ff3b6b74849f9dcf49ce4d5929dcc2"
SPEC = read(PLAN)["design"]


def run(i, e, fraction, days, mode):
    begin = FIRST + (DAYS - days) * 24
    end = len(CLOCK)
    active = ~LABELS[0, i][-days:]
    targets, permits = ROUTES[0, i, e]
    chosen = targets.copy()
    chosen[begin:][~active.repeat(24)] = 0
    params = config(e, 0.05, 0, 10.1)[0]
    params[3] = fraction
    require(
        params[1] == SPEC["杠杆"] and params[2] == SPEC["额度"] and end - begin == days * 24, "时段与额度不符"
    )
    origin = int((CLOCK[begin] + 28800) // 86400)
    state, ledger, log = fresh(SPEC["本金"], days, True)
    event = np.zeros((days * 48, 18))
    stats = np.zeros((days, 4), np.int64)
    rule, length = SPEC["模式"][mode]
    status, h, m, n = budget_session(
        *PRICES[0],
        chosen,
        permits,
        params,
        begin,
        end,
        state,
        origin,
        ledger,
        active,
        2,
        rule,
        length,
        log,
        stats,
        event,
        0,
    )
    if rule not in (2, 3):
        exposure = event[:n]
        require(
            np.all(exposure[:, 9] * exposure[:, 17] <= exposure[:, 16] + 1e-6), "近期成交超出估计风险额度"
        )
    metrics = reconcile(ledger[:, :23], SPEC["本金"], 10, not status)
    trades = log[log[:, 0] > 0] if status else indexes(log, ledger)
    require(n == stats[:, 0].sum(), "重开与复核记录不齐")
    if not status:
        require(abs(ledger[:, 13].sum() - state[0] + SPEC["本金"]) < 1e-6, "账户与逐日记录不同")
    net = state[0] - SPEC["本金"] if not status else None
    row = [
        status,
        int(CLOCK[h] + 60 * m) if status else None,
        net,
        net / (days * 24) if not status else None,
        100 * state[4] if not status else None,
        int(ledger[:, 5].sum()),
        float(ledger[:, 3].sum()),
        float(ledger[:, 4].sum()),
        *stats.sum(0),
        *metrics,
    ]
    return row, ledger, trades, event[:n]


def main():
    start = time.monotonic()
    require(
        digest(PLAN) == KEY
        and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
        and SPEC["模式"] == OLD["模式"]
        and not SPEC["实盘"],
        "试验依据偏离",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__))}
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "资料变化",
        )
        return
    changed, names = build_market()
    require(not changed, "近期交易单位变化")
    reference()
    rows = []
    events = []
    fills = []
    series = {}
    checked = 0
    for days in SPEC["天数"]:
        with np.load(PRIOR / ("ledger.npz" if days == DAYS else "restart.npz"), allow_pickle=False) as f:
            lookup = {tuple(k): v for k, v in zip(f["jobs"], f["days"], strict=True)}
        for i in SPEC["候选"]:
            for e in SPEC["环境"]:
                for fraction in SPEC["复投"]:
                    baseline = lookup[0, i, e, 1, fraction, 2, 0]
                    for mode in range(len(SPEC["模式"])):
                        key = (days, i, e, fraction, mode)
                        result, ledger, logs, actions = run(i, e, fraction, days, mode)
                        if not mode:
                            np.testing.assert_allclose(ledger[:, :23], baseline, atol=1e-6, rtol=0)
                            checked += 1
                        series["-".join(map(str, key))] = ledger
                        rows.append([*key, *result])
                        fills.extend([*key, int(v[0]), names[int(v[1])], *v[2:10]] for v in logs)
                        events.extend([*key, int(v[0]), names[int(v[1])], *v[2:]] for v in actions)
    prefix = ["天数", "候选", "环境", "复投", "模式"]
    details = [
        "状态",
        "失败秒",
        "净额",
        "每小时",
        "回撤",
        "开仓",
        "手续费",
        "资金费",
        "匹配",
        "缩量",
        "缩后成交",
        "缩后无成交",
        "双达标日",
        "最长连续",
        "严格通过",
        "隔夜天数",
        "最差净值日",
        "仅现金达标",
    ]
    require(all(len(row) == len(prefix) + len(details) for row in rows), "汇总字段不符")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUTPUT / "accounts.csv", prefix + details, rows)
    write_csv(
        OUTPUT / "fills.csv",
        prefix + ["时间", "标的", "数量", "价格", "手续费", "毛额", "原因", "余额", "余量", "成本"],
        fills,
    )
    write_csv(
        OUTPUT / "actions.csv",
        prefix
        + [
            "时间",
            "标的",
            "方向",
            "平仓可见",
            "原方向",
            "前次原因",
            "原数量",
            "新数量",
            "成交数量",
            "成交金额",
            "参考价",
            "余额",
            "日初余额",
            "净值",
            "日初净值",
            "日损",
            "剩余",
            "单位损失",
        ],
        events,
    )
    np.savez_compressed(OUTPUT / "days.npz", **series)
    files = {k: digest(OUTPUT / k) for k in ["accounts.csv", "fills.csv", "actions.csv", "days.npz"]}
    frozen(proof, {**meta, "files": files, "checked": checked, "elapsed": time.monotonic() - start})
    print("账户对照", len(rows), checked, len(events), len(fills), time.monotonic() - start)


if __name__ == "__main__":
    main()
