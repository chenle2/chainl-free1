from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_breadth_exit import YEARS
from pilot_daily_loss import DAYS, load_inputs
from pilot_daily_loss import OUTPUT as PRIOR
from pilot_exit_reserve import BLOCKS, CONFIGS, INPUTS, config
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.leveraged_day import simulate
from sim.loss_state import before_loss, context, decisions, fit
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "first-loss-hour-188"
PLAN = OUTPUT.with_suffix(".json")
KEY = "151171b7b37fc89bbc166fed24568f4853ffdcd2b90249c2204dc1e67bec8ed7"
SPEC = read(PLAN)["design"]
MARKET = {}
HISTORY = {}


def start(label):
    return (date.fromisoformat(label + "-01") - date(1970, 1, 1)).days * 86400 - 28800


def prepare():
    load_inputs()
    for alt in (0, 1):
        keys = (*YEARS[1:4], (2026, alt))
        prices = np.concatenate([BLOCKS[k]["tape"][:, -1, :, 0] for k in keys])
        symbols = np.concatenate([BLOCKS[k]["symbols"] for k in keys])
        MARKET[alt] = (CONFIGS[alt], prices, symbols)
    labels = tab(PRIOR / "daily.csv")
    for r in labels.itertuples():
        if r.日损线 != SPEC["日损线"][1]:
            continue
        require(r.复核状态 == 0 and r.配置 == SPEC["配置"] and r.维护率 == SPEC["维护率"], "存在未结清对照")
        HISTORY.setdefault((r.环境, r.退出线, r.排除), []).append(
            (r.名单, r.月份, r.日期, r.期初, r.原净额, r.同额净额)
        )


def prefix(alt, index, cash, settings, arm, hours):
    ledger = np.zeros((1, 17))
    ledger[0, 11] = np.inf
    state = np.array([cash, cash, 0.0, cash, 0.0])
    origin = (CONFIGS[alt][index] + 28800) // 86400
    remaining = hours
    for key, a, b in DAYS[alt, index]:
        if not remaining:
            break
        n = min(remaining, b - a)
        code, _, _ = simulate(*INPUTS[int(settings[8]), arm, key], settings, a, a + n, state, origin, ledger)
        if code:
            return code, ledger[0], state
        remaining -= n
    require(remaining == 0, "小时覆盖不完整")
    return 0, ledger[0], state


def first_crossing(alt, index, cash, original, strict, arm, full):
    if not full[2][2]:
        return -1, False, None
    left, right = 0, 24
    while right - left > 1:
        middle = (left + right) // 2
        probe = prefix(alt, index, cash, strict, arm, middle)
        require(probe[0] == 0, "提前执行时段缺失")
        if probe[2][2]:
            right = middle
        else:
            left = middle
    _, prior, state = prefix(alt, index, cash, strict, arm, left)
    _, base, ref = prefix(alt, index, cash, original, arm, left)
    np.testing.assert_array_equal(prior, base)
    np.testing.assert_array_equal(state, ref)
    code, post, trigger = prefix(alt, index, cash, strict, arm, right)
    require(code == 0 and trigger[2] and not state[2], "首次锁仓时点错误")
    danger = bool(post[12] < 0)
    if post[12] == 0:
        without_profit = strict.copy()
        without_profit[5] = np.inf
        status, test, locked = prefix(alt, index, cash, without_profit, arm, right)
        require(status == 0, "现金触发方向缺少验证")
        danger = bool(locked[2] and test[12] == 0)
        if danger:
            np.testing.assert_array_equal(test, post)
            np.testing.assert_array_equal(locked, trigger)
    stats = np.array(
        [
            state[3] - cash,
            prior[9],
            state[0] - cash,
            prior[3],
            prior[4],
            prior[5],
            prior[6],
            prior[7],
            prior[8],
        ]
    )
    market = context(*MARKET[alt], index + left)
    return left, danger, before_loss(cash, stats, market, left)


def observations(job):
    e, limit, ban = job
    active = 10 if ban else 0
    reference = config(e, SPEC["维护率"], SPEC["配置"], limit)[0]
    tight = reference.copy()
    tight[7] = SPEC["日损线"][1]
    require(reference[7] == SPEC["日损线"][0], "时点日损线变化")
    features = []
    records = []
    for alt, label, t, cash, before, after in HISTORY[job]:
        i = int(np.searchsorted(CONFIGS[alt], t))
        require(CONFIGS[alt][i] == t, "回放时间错误")
        base = prefix(alt, i, cash, reference, active, 24)
        strict = prefix(alt, i, cash, tight, active, 24)
        require(
            base[0] == strict[0] == 0
            and abs(base[1][13] - before) < 1e-7
            and abs(strict[1][13] - after) < 1e-7,
            "当日复核有误",
        )
        hour, danger, observed = first_crossing(alt, i, cash, reference, tight, active, strict)
        require(danger or abs(before - after) < 1e-7, "没有出现风险触发却改变了决策")
        features.append(observed if observed is not None else np.full(18, np.nan))
        records.append((alt, label, t, cash, before, after, hour, danger))
    return records, np.stack(features)


def study(job):
    records, x = observations(job)
    times = np.array([r[2] for r in records])
    diff = np.array([(r[5] - r[4]) / r[3] for r in records])
    valid = np.array([r[0] == 0 and r[7] for r in records])
    models = {m: fit(times, x, diff, valid, start(m), SPEC) for m in sorted({r[1] for r in records})}
    data = []
    verdicts = []
    for event, features in zip(records, x, strict=True):
        alt, label, t, cash, old, new, hour, risk = event
        model = models[label]
        actions, forecast = (
            decisions(features, model, SPEC) if risk else (np.zeros(len(SPEC["规则"]), dtype=bool), None)
        )
        nets = np.where(actions, new, old)
        require(nets[0] == old and abs(nets[1] - new) < 1e-7, "静态方案错误")
        data.append(
            [
                *job,
                alt,
                label,
                t,
                cash,
                old,
                new,
                hour,
                int(risk),
                model.size if model else 0,
                model.known if model else None,
                forecast,
                *[int(a) for a in actions],
            ]
        )
        verdicts.append(nets)
    params = []
    for label, model in models.items():
        if model is None:
            continue
        params.append(
            {
                "month": label,
                "known": model.known,
                "size": model.size,
                "offset": model.offset,
                "center": model.center.tolist(),
                "scale": model.scale.tolist(),
                "coefficient": model.coefficient.tolist(),
            }
        )
    return data, x, np.stack(verdicts), {"job": list(job), "fitted": params}


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items()),
        "计划输入发生变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/loss_state.py"))}
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in saved["files"].items()),
            "归档变化",
        )
        print("已核验")
        return
    prepare()
    jobs = sorted(HISTORY)
    require(len(jobs) == 8, "数据不完整")
    prefix(
        0, int(np.searchsorted(CONFIGS[0], HISTORY[jobs[0]][0][2])), 80.0, config(0, 0.05, 3, 10.1)[0], 0, 12
    )
    prepared = time.monotonic()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        result = list(pool.map(study, jobs))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    rows = [row for v in result for row in v[0]]
    titles = [
        "环境",
        "退出线",
        "剔除",
        "名单",
        "月份",
        "日期",
        "期初",
        "参考净额",
        "收紧净额",
        "首次锁定小时",
        "风险触发",
        "训练数",
        "训练截止",
        "估计",
    ] + SPEC["规则"]
    require(all(len(row) == len(titles) for row in rows), "字段数不符")
    write_csv(OUTPUT / "events.csv", titles, rows)
    frozen(OUTPUT / "models.json", [v[-1] for v in result])
    np.savez_compressed(
        OUTPUT / "inputs.npz",
        features=np.concatenate([v[1] for v in result]),
        net=np.concatenate([v[2] for v in result]),
    )
    files = {k: digest(OUTPUT / k) for k in ("events.csv", "models.json", "inputs.npz")}
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "rows": len(rows),
            "prep": prepared - t,
            "evaluate": time.monotonic() - prepared,
        },
    )
    print("时序逐日复核", len(rows), time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
