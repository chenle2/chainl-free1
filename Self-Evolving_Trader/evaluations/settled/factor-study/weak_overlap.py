import math
from collections import Counter
from pathlib import Path
import numpy as np
from sim.position_signals import load
from sim.group_ledger import read, frozen
from sim.basket import utc
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.net_rate import signals
from conditional_trim import path, evaluate
from family_review import ROOT, SOURCE, validated
from family_coverage import tape, participant, DB, ARCHIVE, early_prices, restored
from reserved_factors import Windowed
from matched_fills import Shortfall

HOME = ROOT / "weak-long-history"
PLAN = "34161d2751805213a0e69919e6652eef392d8af91c54ef08a8968f40e9a883e0"
STEPS = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.25, 0.25), (1.0, 0.0))
LABELS = ("全部条件", "略去持仓量", "略去主动买卖", "略去排名")
CLOCK = (1, 6, 10, 46)


def factors(year, v):
    p = v.panel
    alt = (
        DB
        if year == 2026
        else ROOT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )
    old = load(ARCHIVE, p).entries
    new = load(alt, p).entries
    both = np.isfinite(old) & np.isfinite(new)
    np.testing.assert_array_equal(old[both], new[both])
    src = np.where(np.isfinite(new), new, old)
    gap = src[:, :, 3] - src[:, :, 4]
    rank = np.argsort(np.argsort(gap, axis=1, kind="stable"), axis=1, kind="stable") + 1
    interest = np.zeros_like(gap)
    interest[24:] = np.expm1(src[24:, :, 0] - src[:-24, :, 0])
    total = p.volume.cumsum(0)
    buyer = p.buy.cumsum(0)
    flow = np.zeros_like(gap)
    x = total[6:] - total[:-6]
    flow[6:] = 2 * (buyer[6:] - buyer[:-6]) / np.maximum(x, 1.0e-9) - 1
    eligible = np.isfinite(gap).all(1) & v.live.all(1)
    return rank, interest, flow, eligible, gap


def scan(labels, v, selection, observations, start):
    rank, interest, flow, known, gap = observations
    p = v.panel
    i = start + 2
    cut = i - 2
    long = np.flatnonzero(selection[cut - 2] > 0)
    assert len(long) == 2
    if i >= len(p.time) - 1:
        labels["末端"] += 1
        return []
    assert p.time[cut] + 7200 == p.time[i]
    block = slice(cut - 2, cut + 1)
    if not known[block].all() or not np.isfinite(interest[block][:, long]).all():
        labels["资料缺失"] += 1
        return []
    labels["可检验"] += 1
    ranked = (rank[block] <= 4).all(0)
    growing = (interest[block] > 0).all(0)
    weak = (flow[block] < 0).all(0)
    active = (ranked & growing & weak, ranked & weak, ranked & growing, growing & weak)
    groups = {}
    for test, mask in enumerate(active):
        candidates = [int(j) for j in long if mask[j]]
        if not candidates:
            continue
        selected = min(candidates, key=lambda j: rank[cut, j])
        labels[LABELS[test]] += 1
        groups.setdefault(selected, []).append(test)
    output = []
    for j, tests in groups.items():
        other = next(int(k) for k in long if k != j)
        output.append(
            (
                tests,
                (j, other),
                [
                    int(rank[cut, j]),
                    float(gap[cut, j]),
                    float(interest[cut, j]),
                    float(flow[cut, j]),
                    int(p.time[i]),
                ],
            )
        )
    return output


def replay_cases(outputs, missed, info, engine, model, view, k, basis, candidates, book):
    p = view.panel
    i = k + 960
    wealth, position, reserve, loss, prior, auto = basis
    length = min(len(p.time) - i - 1, 46)
    for cases, ids, stats in candidates:
        left, right = ids
        u, v = p.symbols[left], p.symbols[right]
        active = position[left] > 0 and position[right] > 0
        if auto or not active:
            missed.extend(
                [*info, utc(p.time[i]), u, v, s, "已触发仓位收缩" if auto else "实际多头数量不足"]
                for s in cases
            )
            continue
        a, b = [float(position[j] * p.close[i - 1, j]) for j in ids]
        try:
            paths = [evaluate(view, model, engine, basis, k, ids, amounts) for amounts in STEPS]
        except Shortfall as err:
            raise RuntimeError(f"{utc(p.time[i])} {u} {v} {err}") from err
        assert all(len(r) == length and np.isfinite(r).all() for r in paths)
        np.testing.assert_allclose(paths[0][:, 0], [r[1] for r in book[k : k + length]], atol=1.0e-6, rtol=0)
        forced = float(np.abs(position[~view.live[i]]) @ p.open[i, ~view.live[i]])
        assert view.live[i, left] and view.live[i, right]
        assert abs(paths[0][0, 3] - forced) < 1.0e-6
        assert min(z[0, 3] for z in paths) >= forced - 1.0e-6
        if forced:
            assert [p.symbols[x] for x in np.flatnonzero(~view.live[i] & (abs(position) > 0))] == ["TONUSDT"]
            print("共同退出", utc(p.time[i]), info, forced, flush=True)
            assert int(p.time[i]) == 1782205200
        for mode in cases:
            for horizon in CLOCK:
                if horizon > length:
                    missed.append([*info, utc(p.time[i]), u, v, mode, f"距月末不足{horizon}小时"])
                    continue
                relative = 100 * (
                    p.close[i + horizon - 1, left] / p.close[i - 1, left]
                    - p.close[i + horizon - 1, right] / p.close[i - 1, right]
                )
                start = paths[0][:horizon]
                baseline = start[:, 0].sum()
                for arm, value in enumerate(paths):
                    piece = value[:horizon]
                    net = piece[:, 0].sum()
                    nav = wealth + np.r_[0.0, piece[:, 0].cumsum()]
                    draw = 100.0 * max(1 - nav / np.maximum.accumulate(nav))
                    change = net - baseline
                    fee = piece[:, 1].sum() - start[:, 1].sum()
                    paid = piece[:, 2].sum() - start[:, 2].sum()
                    reserve_change = piece[-1, 5] - start[-1, 5]
                    target = a * STEPS[arm][0] + b * STEPS[arm][1]
                    outputs.append(
                        [
                            *info,
                            utc(p.time[i]),
                            u,
                            v,
                            mode,
                            arm,
                            horizon,
                            *stats[:4],
                            float(loss[left]),
                            int(prior[left] <= 0),
                            a,
                            b,
                            target,
                            max(0.0, piece[0, 3] - forced),
                            relative,
                            baseline,
                            net,
                            change,
                            draw,
                            fee,
                            paid,
                            reserve_change,
                            change + fee + paid + reserve_change,
                            int(piece[-1, 4]),
                            int(start[-1, 4]),
                        ]
                    )


def run(job):
    y, omit, split = job
    config = participant("rate")
    assert config["spec"]["members"][0]["stride"] == 48
    months, begin, end = tape(y, omit, False)
    quote = early_prices if y == 2023 else restored
    a, _, paths, failed, receipt = validated(y, omit, "slow")
    assert failed.empty
    reference = {(int(r.启动), int(r.延迟秒)): paths[i] for i, r in a.iterrows() if r.费用 == "regular"}
    frames = []
    for lo, hi, view, n, _, _, f in months:
        assert n == 960
        ranked = signals(f, config["spec"]["members"][0])
        frames.append((lo, hi, view, ranked, factors(y, view)))
    signals_checked = Counter()
    entries = []
    gaps = []
    cases = []
    for phase in range(split, 48, 2):
        grid = []
        for lo, hi, v, ranked, indicators in frames:
            scheduled = np.arange(len(v.panel.time) - 960) % 48 == phase
            proposals = {}
            for origin in np.flatnonzero(scheduled):
                signals_checked["批次"] += 1
                decisions = scan(signals_checked, v, ranked, indicators, origin + 960)
                if decisions:
                    proposals[origin + 2] = decisions
            grid.append((lo, hi, v, ranked, scheduled, proposals))
        for lag in (0, 60, 180):
            info = [y, omit, phase, lag]
            maker = Windowed(lag, config["scenario"]["costs"], quote)
            trial = Windowed(lag, config["scenario"]["costs"], quote)
            maker.ends = {utc(a)[:7]: b for a, b, *_ in grid}
            trial.ends = maker.ends
            wealth = 10000.0
            net = []
            for lo, hi, v, ranked, due, hypotheses in grid:
                ledger, trades, assets, basis = path(v, config, lo, hi, ranked, due, maker, phase, wealth)
                assert len(ledger) == (hi - lo) // 3600
                net.extend(r[1] for r in ledger)
                wealth = ledger[-1][2]
                for k, h in hypotheses.items():
                    replay_cases(entries, gaps, info, trial, config, v, k, basis[k], h, ledger)
            np.testing.assert_allclose(net, reference[phase, lag], atol=1.0e-6, rtol=0)
            assert maker.tally["estimated"] == trial.tally["estimated"] == 0
            cases.append([*info, len(net), math.fsum(net), len(maker.records)])
        if phase % 8 in (6, 7):
            print(job, phase, len(entries), len(gaps), flush=True)
    out = HOME / f"{y}-{omit}-{split}"
    out.mkdir(parents=True, exist_ok=True)
    signature = {}
    head = "年 剔除LAB 起点 延迟 "
    for name, fields, records in [
        (
            "cases",
            "决策时间 目标 多头对照 条件 动作 小时 排名 对数比 持仓增幅 主动量差 首小时目标损益 新仓 目标敞口 对照敞口 拟减仓金额 实际减仓金额 相对价格 原方案净收益 净收益 增量 回撤 费用差 资金费差 预留成本差 交易前差异 后续减仓 原减仓",
            entries,
        ),
        ("gaps", "决策时间 目标 多头对照 条件 原因", gaps),
        ("baseline", "小时 净收益 成交数", cases),
    ]:
        file = out / (name + ".csv")
        names = (head + fields).split()
        assert all(len(r) == len(names) for r in records)
        write_csv(file, names, records)
        signature[file.name] = digest(file)
    assert len(cases) == 72 and signals_checked["批次"] == (end - begin) // 7200
    frozen(
        out / "summary.json",
        dict(
            plan=PLAN,
            correction=CORRECTION,
            inputs=receipt,
            script=digest(Path(__file__)),
            engine=digest(SOURCE / "conditional_trim.py"),
            counts=dict(signals_checked),
            files=signature,
        ),
    )
    return job, len(entries), len(gaps), signals_checked["全部条件"]


CORRECTION = "d46205a866f882b2f01639af2d57877a578d265ba9cd6b8fb171a735f1fb6a3d"
if __name__ == "__main__":
    for name, signature in (("weak-long-history", PLAN), ("weak-history-overlap", CORRECTION)):
        file = ROOT / (name + ".json")
        assert digest(file) == signature and all(
            digest(ROOT / k) == v for k, v in read(file)["sources"].items()
        )
    print(run((2026, 1, 1)))
