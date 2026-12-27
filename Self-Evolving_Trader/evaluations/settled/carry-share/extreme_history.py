from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from study import E, OUT, POOL, CACHE, MARKS, NAMES, STD, STRESS
from sim.basket import timestamp, utc
from sim.rate_audit import write_csv
from sim.net_rate import rate_summary
from sim.validate_accounts import periods, load_models
from sim.group_ledger import read
from minute_panel import dataset, ROOT
from guarded_path import intrabar
from dataclasses import replace
from sim.validate_accounts import phases as phase_count
from collections import defaultdict
import sys


def lineup():
    group = ["adaptive-6h-" + name for name in NAMES]
    reference = ["rate-short", "ridge-short", "growth-short", "growth-skew"]
    _, new = load_models(E / "live/staggered", group)
    _, old = load_models(E / "live/aligned/evidence/d26-03", reference)
    return {**new, **old}


CHECKS = {
    "维持仓位": (0, 0.0, 0.0),
    "单币亏损10%": (3, 0.10, 0.0),
    "单币亏损20%": (3, 0.20, 0.0),
    "单币亏损40%": (3, 0.40, 0.0),
    "组合亏损5%": (4, 0.05, 0.0),
    "组合亏损10%": (4, 0.10, 0.0),
    "组合亏损20%": (4, 0.20, 0.0),
    "单币盈利10%回落5%": (1, 0.10, 0.05),
    "单币盈利20%回落10%": (1, 0.20, 0.10),
}
CONTROL = next(iter(CHECKS))
VARIANTS = {"常规": (STD, 1, 0.01), "延迟5分钟": (STD, 5, 0.01), "成本加压": (STRESS, 1, 0.0025)}


def simulate(mo, name, plan, phase, start, table, method, variant, blocked):
    a = mo.view
    f = a.panel
    m = mo.models[name]
    first = mo.initial + phase
    w, stride = plan
    assert stride == 6
    scenario, wait, cap = VARIANTS[variant]
    tape = np.zeros(12)
    limit = np.inf if m.get("reinvest") else m["capital"]
    lag = m["lag_hours"]
    x = intrabar(
        f.open,
        f.close,
        a.volume,
        f.funding,
        np.broadcast_to(f.ticks, f.open.shape),
        a.step,
        a.minimum,
        a.min_amount,
        a.live,
        w,
        first,
        stride,
        start,
        limit,
        scenario.spread,
        scenario.slippage,
        scenario.commission,
        lag,
        m["threshold"],
        0.0025,
        0.25,
        (0.0, False, 1, lag, 0.0),
        np.empty((0, 0)),
        table,
        mo.initial,
        tape,
        wait,
        CHECKS[method],
        cap,
        blocked,
    )
    path = np.r_[np.zeros(phase), x[0]]
    assert x[6] <= 1.0001 and np.isfinite(path).all()
    if method == CONTROL:
        rp, meta, _, cut = mo.settle(name, phase, lag, scenario, start, plan)
        assert len(path) == len(rp)
        safe = min(cut, (int(tape[11]) - 1) // 60 + phase if tape[11] else len(rp))
        np.testing.assert_allclose(rp[:safe], path[:safe], atol=1.0e-7, rtol=1.0e-10)
        if safe == len(rp):
            np.testing.assert_allclose(meta[1:], x[1:8], rtol=1.0e-10, atol=1.0e-7)
        assert not tape[0] and not tape[1]
    return path, np.r_[x[2], x[3], x[4], x[5], tape]


def alternate_source(mo, table):
    meta = read(ROOT / "checked" / (utc(mo.start)[:7] + ".json"))
    blocked = np.zeros(len(table), np.bool_)
    if not meta.get("uncertain"):
        return mo, blocked
    files = {}
    for name, day, h in meta["uncertain"]:
        t = (timestamp(day) - mo.start) // 3600 + h
        blocked[t] = True
        path = ROOT / "raw" / (name + "-" + day + ".npz")
        with np.load(path, allow_pickle=False) as raw:
            values = raw["values"][60 * h : 60 * (h + 1)]
        valid = values[values[:, 4] > 0]
        if not len(valid):
            raise ValueError(("未找到成交", name, day, h))
        files[t, name] = (
            valid[0, 0],
            valid[:, 1].max(),
            valid[:, 2].min(),
            valid[-1, 3],
            valid[:, 4].sum(),
            valid[:, 6].sum(),
        )
    columns = ("open", "high", "low", "close", "volume", "buy")
    p = mo.view.panel
    changed = {col: getattr(p, col).copy() for col in columns}
    for (offset, symbol), line in files.items():
        for key, value in zip(columns, line):
            changed[key][offset + mo.initial, p.symbols.index(symbol)] = value
    panel = replace(p, **changed)
    return replace(mo, view=replace(mo.view, panel=panel)), blocked


def study_one(job):
    name, shift, policies, cases = job
    m = lineup()[name]
    risk = dict(MARKS)
    for d in ("2022-05-11", "2022-05-12"):
        risk[timestamp(d)] = E / "extreme"
    memo = {}
    first = timestamp("2022-01-01")
    end = timestamp("2026-12-25")
    for mo in periods(POOL, CACHE, {name: m}, first, end, risk):
        plan = mo.plan(name, shift, 1)
        table = dataset(mo)
        if mo.stress:
            table = table.copy()
            for when, market in mo.stress.items():
                idx = (when - mo.start) // 3600
                marks = market.reshape(24, 60, 20, 3)
                table[idx : idx + 24, :, :, 3] = np.maximum(table[idx : idx + 24, :, :, 3], marks[:, :, :, 0])
                table[idx : idx + 24, :, :, 4] = np.minimum(table[idx : idx + 24, :, :, 4], marks[:, :, :, 1])
        adjusted, suspended = alternate_source(mo, table)
        for case, version in cases:
            active, mask = (mo, suspended) if version == "小时源" else (adjusted, np.zeros_like(suspended))
            for method in policies:
                idx = (name, shift, case, version, method)
                q = memo.setdefault(
                    idx,
                    dict(
                        equity=10000.0,
                        pnl=[],
                        amount=0.0,
                        fees=0.0,
                        fund=0.0,
                        worst=1.0e4,
                        stopped=None,
                        signals=0,
                        unfilled=0.0,
                        fills=0,
                    ),
                )
                if q["stopped"] is not None:
                    q["pnl"].append(np.zeros(len(table)))
                    continue
                before = q["equity"]
                path, extra = simulate(active, name, plan, shift, before, table, method, case, mask)
                if extra[-1]:
                    q["stopped"] = utc(mo.start + (shift * 60 + int(extra[-1]) - 1) * 60)
                    assert np.isclose(path.sum(), -before, atol=1.0e-5)
                q["pnl"].append(path)
                q["equity"] += path.sum()
                q["amount"] += extra[13]
                q["fees"] += extra[0]
                q["fund"] += extra[1]
                q["worst"] = min(q["worst"], extra[11])
                q["signals"] += extra[4]
                q["unfilled"] += extra[9]
                q["fills"] += extra[2]
    out = []
    for k, v in memo.items():
        p = np.concatenate(v["pnl"])
        assert len(p) == (end - first) // 3600
        r = rate_summary(p, 1.0e4)
        out.append(
            [
                *k,
                len(p),
                r["usdt_per_hour"],
                r["max_dd_pct"],
                v["stopped"],
                v["worst"],
                v["amount"] / len(p),
                v["fees"],
                v["fund"],
                int(v["signals"]),
                v["unfilled"],
                int(v["fills"]),
            ]
        )
    print("run", name, shift, len(out), flush=True)
    return out


def execute(tag, cpu, tier):
    active = list(lineup())
    selected = list(CHECKS)
    cases = [("常规", "小时源"), ("常规", "逐笔源"), ("延迟5分钟", "逐笔源"), ("成本加压", "逐笔源")]
    if tier == "warmup":
        jobs = [("growth-short", 61, selected, cases)]
    elif tier == "screen":
        jobs = [(name, shift, selected, cases) for name in active for shift in (0, 1, 4, 5, 61, 64)]
    elif tier == "all":
        selected = [CONTROL, "单币亏损20%", "单币亏损40%", "组合亏损10%", "组合亏损20%"]
        cases = [("常规", "小时源"), ("常规", "逐笔源")]
        mk = lineup()
        jobs = [(name, i, selected, cases) for name in active for i in range(phase_count(mk[name]))]
    else:
        raise ValueError(tier)
    if cpu == 1:
        output = sum(map(study_one, jobs), [])
    else:
        with ProcessPoolExecutor(max_workers=cpu, mp_context=get_context("spawn")) as pool:
            output = sum(pool.map(study_one, jobs), [])
    output = sorted(output, key=lambda z: z[:5])
    write_csv(
        OUT / (tag + "-detail.csv"),
        [
            "账户",
            "调仓相位",
            "执行情景",
            "异源行情处理",
            "盘中规则",
            "自然小时",
            "每小时净收益 USDT",
            "最大小时回撤 %",
            "不利价格触及零的时点 UTC",
            "分钟不利权益下限",
            "平均持仓额",
            "成交成本",
            "资金费支出",
            "提前退出触发次数",
            "未完成的退出额",
            "成交笔数",
        ],
        output,
    )
    groups = defaultdict(dict)
    for h in output:
        groups[h[0], h[2], h[3], h[4]][h[1]] = h
    records = []
    for (name, case, v, method), grid in groups.items():
        ref = groups[name, case, v, CONTROL]
        values = [h[6] for h in grid.values()]
        paired = [h[6] - ref[phase][6] for phase, h in grid.items()]
        records.append(
            [
                name,
                case,
                v,
                method,
                len(grid),
                np.median(values),
                np.mean(values),
                min(values),
                np.median(paired),
                sum(x > 1e-8 for x in paired),
                sum(bool(h[8]) for h in grid.values()),
                max(h[7] for h in grid.values()),
                np.median([h[10] for h in grid.values()]),
                np.median([h[13] for h in grid.values()]),
            ]
        )
    write_csv(
        OUT / (tag + ".csv"),
        [
            "账户",
            "执行情景",
            "异源行情处理",
            "盘中规则",
            "调仓相位数",
            "每小时净收益中位数",
            "均值",
            "最低每小时",
            "配对增益中位数",
            "增益为正的起点数",
            "分钟不利权益触及零次数",
            "最差回撤 %",
            "平均持仓额中位数",
            "提前退出次数中位数",
        ],
        records,
    )
    print("finish", len(output), len(records), flush=True)


if __name__ == "__main__":
    execute(sys.argv[1], int(sys.argv[2]), sys.argv[3])
