from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pilot_current_block import OUTPUT as LATEST
from pilot_execution_mix import OUTPUT as MARKET
from pilot_exit_reserve import config
from pilot_overnight import (
    CANDIDATES,
    CODES,
    CONFIGS,
    DATE,
    INPUTS,
    STARTS,
    initialize,
    routes,
)
from pilot_overnight import OUTPUT as HISTORICAL
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.overnight_cash import reconcile
from sim.partial_account import staged
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "partial-entry-215"
PLAN = OUTPUT.with_suffix(".json")
KEY = "c3599cf07a6c5139f0ee48acb7356c9fa0210fe4840000c0ed14ec48ea0082ea"
SPEC = read(PLAN)["design"]


def fresh(cash, n, record):
    state = np.array([cash, cash, 0.0, cash, 0.0, cash, cash, 0.0])
    days = np.zeros((n, 28))
    days[:, 11] = np.inf
    audit = np.zeros((n * 96, 16)) if record else np.empty((0, 16))
    return state, days, audit


def indexes(report, days):
    trace = report[report[:, 0] > 0]
    if len(trace):
        require(
            abs(trace[:, 4].sum() - days[:, 3].sum()) < 1e-6
            and abs(trace[:, 5].sum() - days[:, 2].sum()) < 1e-6,
            "成交金额核对不同",
        )
        new = trace[(trace[:, 6] == 0) | (trace[:, 6] >= 5)]
        require(len(new) == int(days[:, 5].sum() + (trace[:, 6] == 5).sum()), "加仓或首次开仓数不符")
        require(np.all(new[:, 12] <= new[:, 11] + 1e-7), "同一意向补入超过目标")
    return trace


def verify_history():
    initialize()
    scenarios = {alt: (a, b, parts) for alt, label, a, b, parts, _ in STARTS if label == "全程"}
    result = []
    with (
        np.load(HISTORICAL / "days.npz", allow_pickle=False) as prior,
        np.load(HISTORICAL / "fills.npz", allow_pickle=False) as fills,
    ):
        ledger = prior["ledger"]
        for i, (env, mm, ban, index, policy) in enumerate(prior["jobs"]):
            version = CANDIDATES[int(index)]
            cfg = routes(int(env), mm, int(ban), 1, version, CODES)
            for alt, (a, b, parts) in scenarios.items():
                active = CODES[alt, int(ban)][version] >= 0
                origin = (CONFIGS[alt][a] + 28800) // 86400
                key = (int(env), float(mm), int(ban), int(index), int(policy), alt)
                state, days, audit = fresh(80.0, len(active), True)
                require((b - a) // 24 == len(active) == len(DATE[alt]), "日期错位")
                for code, left, right in parts:
                    status, h, m = staged(
                        *INPUTS[int(cfg[8]), 200, code],
                        cfg,
                        left,
                        right,
                        state,
                        origin,
                        days,
                        active,
                        int(policy),
                        audit,
                        0,
                        0,
                    )
                    require(not status, f"原始路径核对失败 {key} {status} {h} {m}")
                np.testing.assert_allclose(days[:, :23], ledger[i, alt], atol=1e-7, rtol=0)
                trace = indexes(audit, days)
                previous = fills["-".join(map(str, key))]
                np.testing.assert_allclose(trace[:, :10], previous, atol=1e-7, rtol=0)
                result.append([*key, len(days), len(trace), state[0], state[4]])
    return result


def recent():
    dataset = np.load(MARKET / "snapshot.npz", allow_pickle=False)
    quotes = tuple(dataset[k] for k in ("clock", "ranges", "lot", "market", "tape", "mark"))
    names = dataset["names"]
    require(len(quotes[0]) == 24 * (SPEC["观测天数"] + 1), "近期日历范围变化")
    with np.load(LATEST / "ledger.npz", allow_pickle=False) as controls:
        jobs = controls["jobs"]
        all_days = controls["days"]
    fills = tab(LATEST / "fills.csv")
    accounts = []
    traces = []
    results = []
    for row_id, (scenario, n, e, filtering, f, held, prior) in enumerate(jobs):
        version, index, env, gate, policy, warm = map(int, (scenario, n, e, filtering, held, prior))
        require(not version, "最新市场采用了不同的交易单位")
        active = ~dataset[f"pause-{index}"] if gate else np.ones(4, dtype=bool)
        signal = dataset[f"selected-{index}-{env}"].copy()
        signal[24:][~active.repeat(24)] = 0
        permit = dataset[f"permit-{index}-{env}"]
        params = config(env, 0.05, 0, 10.1)[0]
        params[3] = f
        cash = all_days[row_id, 0, 0]
        for i, (grace, method) in enumerate(SPEC["规则"]):
            state, days, audit = fresh(cash, 4, True)
            first = (SPEC["参照开始"] + SPEC["偏移"]) // 86400
            status, h, m = staged(
                *quotes,
                signal,
                permit,
                params,
                24,
                120,
                state,
                first,
                days,
                active,
                policy,
                audit,
                grace,
                method,
            )
            require(not status, f"近期路径缺口 {status} {h} {m}")
            trace = indexes(audit, days)
            check = reconcile(days, cash, 10.0, True)
            if not i:
                np.testing.assert_allclose(days[:, :23], all_days[row_id], atol=1e-7, rtol=0)
                raw = fills[
                    (fills.规则版本 == version)
                    & (fills.候选 == index)
                    & (fills.环境 == env)
                    & (fills.暂停策略 == gate)
                    & (fills.复投 == f)
                    & (fills.隔夜 == policy)
                    & (fills.承接 == warm)
                ]
                np.testing.assert_array_equal(raw.标的.values, names[trace[:, 1].astype(int)])
                np.testing.assert_allclose(raw.iloc[:, 7], trace[:, 0], atol=0, rtol=0)
                np.testing.assert_allclose(raw.iloc[:, 9:], trace[:, 2:10], atol=1e-7, rtol=0)
                base = trace.copy()
            same = bool(np.array_equal(base[:, :7], trace[:, :7]))
            delta = days[:, 13].sum() - all_days[row_id, :, 13].sum()
            require(not same or abs(delta) < 1e-6, "成交一致但出现增量")
            header = [index, env, gate, f, policy, warm, i]
            accounts.append(
                [
                    *header,
                    cash,
                    state[0],
                    state[0] - cash,
                    delta,
                    state[4] * 100,
                    int(not same),
                    days[:, 5].sum(),
                    days[:, 23].sum(),
                    days[:, 24].sum(),
                    days[:, 25].sum(),
                    days[:, 26].sum(),
                    days[:, 27].sum(),
                    days[:, 3].sum(),
                    days[:, 4].sum(),
                    days[:, 7].sum(),
                    days[:, 19].min(),
                    check[0],
                ]
            )
            results.append(days)
            for order in trace:
                traces.append([*header, int(order[0]), names[int(order[1])], *order[2:]])
    dataset.close()
    return accounts, results, traces


def main():
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "登记资料变动",
    )
    cert = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/partial_account.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / f) == v for f, v in old["files"].items()),
            "历史证据变化",
        )
        return
    checks = verify_history()
    print("长期对照", len(checks), sum(r[-3] for r in checks), time.monotonic() - t, flush=True)
    accounts, balances, fills = recent()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    header = ["候选", "环境", "暂停策略", "复投", "隔夜", "承接", "补单方案"]
    names = [
        "期初",
        "期末",
        "净额",
        "变化",
        "回撤",
        "改变",
        "开仓",
        "后续笔数",
        "后续金额",
        "新增首单",
        "预算收紧",
        "重试",
        "手续费",
        "资金费",
        "开仓金额",
        "最差权益日",
        "双达标",
    ]
    columns = [
        "时点",
        "标的",
        "数量",
        "价格",
        "手续费",
        "毛额",
        "原因",
        "余额",
        "余量",
        "成本",
        "计划金额",
        "原数量",
        "累计成交",
        "保护价",
        "参考价",
        "延后",
    ]
    require(
        all(len(a) == len(header) + len(names) for a in accounts)
        and all(len(a) == len(header) + len(columns) for a in fills),
        "字段缺失",
    )
    write_csv(
        OUTPUT / "checks.csv",
        ["环境", "维持率", "剔除", "候选", "隔夜", "名单", "天数", "成交", "期末", "回撤"],
        checks,
    )
    write_csv(OUTPUT / "accounts.csv", header + names, accounts)
    write_csv(OUTPUT / "fills.csv", header + columns, fills)
    np.savez_compressed(
        OUTPUT / "ledger.npz", days=np.stack(balances), jobs=np.array([r[:7] for r in accounts])
    )
    files = {f: digest(OUTPUT / f) for f in ("accounts.csv", "checks.csv", "fills.csv", "ledger.npz")}
    frozen(
        proof,
        {
            **cert,
            "files": files,
            "long": len(checks),
            "recent": len(accounts) // len(SPEC["规则"]),
            "seconds": time.monotonic() - t,
        },
    )
    print("近期轨迹", len(accounts), time.monotonic() - t)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "参数错误")
    main()
