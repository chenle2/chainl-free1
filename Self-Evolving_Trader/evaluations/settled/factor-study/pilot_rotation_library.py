from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_boundary_liquidity import SPEC as LIMITS
from pilot_breadth_exit import YEARS, shortlist
from pilot_exit_reserve import SPEC as BUDGETS
from pilot_exit_reserve import config
from pilot_leveraged_calendar import routing
from pilot_prehistory import OUTPUT as WARM
from pilot_sequence import DATA, portion, prepare, settings
from pilot_shadow_reserve import OUTPUT as REFERENCE
from pressure_audit import HOME
from pressure_net_orders import WEIGHTS

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.calendar_windows import pieces
from sim.continuous_cash import run_section
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.rotation_candidates import ranked_slots, unique_schedules
from sim.slot_cost import without

OUTPUT = HOME / "rotation-library-199"
PLAN = OUTPUT.with_suffix(".json")
KEY = "25c2f940b264466c98f78dddc5902e167b426d3c41bdd6d5d65f452cd2e119a7"
SPEC = read(PLAN)["design"]
SERIES = SPEC["起点"] + np.arange(-SPEC["参考天数"], SPEC["期限"]) * 86400
RANGES = {}
SOURCES = {}
KNOWN = {}
PARAMS = {}


def initialize():
    prepare()
    for key in YEARS:
        SOURCES[key] = portion(key, 0, 12)
        for base in SPEC["基础"]:
            data = WEIGHTS[(*key, base)]
            np.testing.assert_array_equal(data[52], data[53])
            np.testing.assert_array_equal(data[43], data[41])
            require(all(data[i].shape == SOURCES[key][6].shape for i in SPEC["编号"]), "原始策略维度不同")
    for e in SPEC["环境"]:
        pair = BUDGETS["倍数及敞口"].index([2, SPEC["名义上限"]])
        PARAMS[e] = config(e, SPEC["维持率"], pair, SPEC["止盈触发"])[0]
        require(PARAMS[e][1] == 2 and PARAMS[e][2] == SPEC["名义上限"], "逐仓比例变化")
    with (
        np.load(REFERENCE / "reference.npz", allow_pickle=False) as original,
        np.load(WARM / "warmup.npz", allow_pickle=False) as prefix,
    ):
        np.testing.assert_array_equal(SERIES[: SPEC["参考天数"]], prefix["time"])
        for alt in (0, 1):
            keys = (*YEARS[:4], (2026, alt))
            lengths = [len(SOURCES[k][0]) for k in keys]
            hours = np.concatenate([SOURCES[k][0] for k in keys])
            np.testing.assert_array_equal(SERIES[SPEC["参考天数"] :], original[f"{alt}-dates"])
            for ban in (0, 1):
                KNOWN[alt, ban] = np.vstack([prefix[f"prefix-{ban}"], original[f"{alt}-{ban}-reference"]])
            for i, t in enumerate(SERIES):
                a = int(np.searchsorted(hours, t))
                require(hours[a] == t and hours[a + 23] + 3600 == t + 86400, "年界时间错位")
                RANGES[alt, i] = [(keys[j], start, stop) for j, start, stop in pieces(lengths, a, a + 24)]


def candidate(key, model, e):
    family, rule = model
    weight = WEIGHTS[(*key, family)][rule]
    raw = SOURCES[key]
    args = settings((2, SPEC["候选基准"], int(PARAMS[e][8]), 0, 1))
    proposed = shortlist(*raw[1:6], weight, raw[7], raw[9], args)
    targets = ranked_slots(weight, DATA[key].symbols, raw[1], proposed)
    if list(model) == SPEC["控制"]:
        reference = routing(key, args, weight, np.ones_like(weight))
        np.testing.assert_array_equal(targets, reference[6])
    return targets


def sanitize(target, key, ban, e):
    s = SOURCES[key]
    names = DATA[key].symbols
    choices = without(target, names, SPEC["预警排除"]) if ban else target
    profile = predicted_depth(s[0], s[1], s[4], names, s[2], choices, LIMITS)
    revised, mask, _ = boundary_plan(choices, np.ones_like(s[6]), profile, PARAMS[e][0] * PARAMS[e][2], 5)
    return (*s[:6], revised, mask)


def daily(keyed, i, alt, params):
    stamp = int(SERIES[i])
    first = (stamp + SPEC["日界"]) // 86400
    initial = SPEC["初始"]
    state = np.array([initial, initial, 0.0, initial, 0.0])
    ledger = np.zeros((1, 17))
    ledger[0, 11] = np.inf
    entries = np.zeros((24, 2), dtype=np.int8)
    pos = 0
    for key, a, b in RANGES[alt, i]:
        data = keyed[key]
        entries[pos : pos + b - a] = data[6][a:b]
        pos += b - a
    require(pos == 24, "日内意向不完整")
    for key, a, b in RANGES[alt, i]:
        data = keyed[key]
        flag, h, m = run_section(*data, params, a, b, state, first, ledger, 1, 4.0)
        if flag:
            return flag, int(data[0][h] + 60 * m), ledger[0], entries
    require(abs(ledger[0, 1] - initial - ledger[0, 13]) < 1e-6 and ledger[0, 1] > 0, "参考资金未核对")
    return 0, -1, ledger[0], entries


def evaluate(model):
    shape = (2, 2, 2, len(SERIES))
    statuses = np.full(shape, -1, dtype=np.int8)
    failed = np.full(shape, -1, dtype=np.int64)
    ledger = np.zeros((*shape, 17))
    routes = np.zeros((*shape, 24, 2), dtype=np.int8)
    for e in SPEC["环境"]:
        source = {k: candidate(k, model, e) for k in YEARS}
        for ban in (0, 1):
            keyed = {k: sanitize(source[k], k, ban, e) for k in YEARS}
            for alt in (0, 1):
                for i in range(len(SERIES)):
                    index = e, ban, alt, i
                    if alt == 1 and SERIES[i] + 86400 <= SOURCES[(2026, 1)][0][0]:
                        original = e, ban, 0, i
                        statuses[index] = statuses[original]
                        failed[index] = failed[original]
                        ledger[index] = ledger[original]
                        routes[index] = routes[original]
                        continue
                    state, issue, values, plan = daily(keyed, i, alt, PARAMS[e])
                    statuses[index] = state
                    failed[index] = issue
                    ledger[index] = values
                    routes[index] = plan
                if list(model) == SPEC["控制"]:
                    net = np.where(statuses[e, ban, alt] == 0, ledger[e, ban, alt, :, 13], np.nan)
                    np.testing.assert_allclose(net, KNOWN[alt, ban][:, e], atol=1e-6, rtol=0, equal_nan=True)
    require((statuses >= 0).all(), "年界候选资料缺失")
    return statuses, failed, ledger, routes


def store_data(jobs, results):
    codes, failed, data, orders = [np.stack([r[k] for r in results]) for k in range(4)]
    reps = unique_schedules(orders)
    n = SPEC["参考天数"]
    rows = []
    for k, (family, rule) in enumerate(jobs):
        for e, b, alt in product(range(2), repeat=3):
            flags = codes[k, e, b, alt, n:]
            day = data[k, e, b, alt, n:]
            ok = flags == 0
            net = day[ok, 13]
            rows.append(
                [
                    family,
                    rule,
                    int(reps[k]),
                    e,
                    b,
                    alt,
                    int(ok.sum()),
                    int((flags == 1).sum()),
                    int((flags == 2).sum()),
                    int((flags == 3).sum()),
                    int((day[ok, 5] > 0).sum()),
                    int((net >= SPEC["日目标"]).sum()),
                    int((net > 0).sum()),
                    net.sum(),
                    day[ok, 3].sum(),
                    day[ok, 4].sum(),
                    net.sum() / (len(ok) * 24) if ok.all() else None,
                ]
            )
    write_csv(
        OUTPUT / "controls.csv",
        [
            "来源",
            "编号",
            "行为序号",
            "环境",
            "剔除",
            "名单",
            "完整日",
            "强平",
            "缺价",
            "未平",
            "活跃日",
            "达标日",
            "正日",
            "净额",
            "手续费",
            "资金费",
            "完整时薪",
        ],
        rows,
    )
    np.savez_compressed(
        OUTPUT / "targets.npz", series=SERIES, jobs=np.array(jobs), choices=orders, unique=reps
    )
    np.savez_compressed(OUTPUT / "days.npz", ledger=data, failed=failed, status=codes)
    return len(set(reps.tolist()))


def main(workers):
    t = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items()), "输入变化"
    )
    cert = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "model": digest(Path("sim/rotation_candidates.py")),
    }
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    initialize()
    jobs = list(product(SPEC["基础"], SPEC["编号"]))
    baseline = tuple(SPEC["控制"])
    check = evaluate(baseline)
    start = time.monotonic()
    print("参考策略已验证", baseline, len(jobs), start - t, flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("fork")) as pool:
        results = list(pool.map(evaluate, jobs))
    for a, b in zip(check, results[jobs.index(baseline)], strict=True):
        np.testing.assert_array_equal(a, b)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    count = store_data(jobs, results)
    files = {f: digest(OUTPUT / f) for f in ("controls.csv", "targets.npz", "days.npz")}
    frozen(
        proof,
        {
            **cert,
            "files": files,
            "candidates": len(jobs),
            "separate": count,
            "prep": start - t,
            "elapsed": time.monotonic() - t,
        },
    )
    print("策略行为", len(jobs), count, time.monotonic() - t)


if __name__ == "__main__":
    main(int(sys.argv[1]))
