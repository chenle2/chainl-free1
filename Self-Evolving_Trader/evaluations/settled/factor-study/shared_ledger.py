from __future__ import annotations
import math
import sys
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc
from paired_engine import history, planned, config, GROUPS
from family_review import ROOT, CASES, SOURCE
from combine_volumes import Captured, common
from cash_replay_2022 import SPLIT, calendar, delivery, settlement, Shortfall
from normalized_2022 import prices
from allocation_scale import simulate
from loss_engine import decompose
from minute_table import month_table

POLICY = "93a5d83ccc9d4f01514315f344e7d22770e76181edab2fdbd868a93c87a1d240"
FOLDER = ROOT / "net-positions-budget"
REG = "regime-half"
KEEP = "relative-ratio-buffer"
GRID = ([2500, 5000], [3750, 3750], [7500, 0], [0, 7500], [1250, 2500], [2500, 0], [0, 5000], [2500, 0])
LABELS = (
    "合并原金额",
    "等额配置",
    "反弹减半",
    "优先留仓",
    "合并金额减半",
    "反弹同时调仓",
    "留仓同时调仓",
    "反弹原时点",
    "分开同时交易",
    "分开各自交易",
)
COLUMNS = "年 递补 情景 起点 延迟 版本 方案"
STATS = "总小时 净收益 每小时 最大回撤 最差日 最差小时 平均持仓 交易成本 资金费净支出 成交数 部分 未成交 最大持仓金额 峰值名义敞口占权益 总敞口超过权益时数 启动时钟动作数 合约金额受限 预计目标偏差 方向贡献 选币贡献 仓位贡献 成本影响 资金费影响 退出准备影响"


def prior(y, o, tier):
    frame = {}
    for lag in SPLIT[tier]:
        if y == 2022:
            folder = ROOT / "stress-2022/sizing"
            manifest = read(folder / "registry.json")
            refs = manifest["files"]
        else:
            folder = ROOT / f"capacity-check/{tier}-{lag}"
            manifest = read(folder / "summary.json")
            refs = manifest["data"]
        assert all(digest(folder / key) == v for key, v in refs.items())
        data = pd.read_csv(folder / "accounts.csv")
        if y == 2022:
            with np.load(folder / "roll.npz", allow_pickle=False) as f:
                x = f["net"].reshape(-1)
                bounds = np.arange(0, len(x) + 1, 8760)
            data = data[(data.情景 == tier) & (data.延迟 == lag)].rename(
                columns={"启动": "起点", "资金上限": "上限"}
            )
        else:
            with np.load(folder / "hours.npz", allow_pickle=False) as f:
                x = f["values"]
                bounds = f["offsets"]
            data = data[(data.跨年 == 0) & (data.剔除LAB == o) & (data.年 == y) & (data.本金 == 10000)]
        for v, name, amount in [(7, REG, 2500), (6, KEEP, 5000)]:
            for i, r in data[(data.策略 == name) & (data.上限 == amount)].iterrows():
                frame[v, int(r.起点), lag] = (x[bounds[i] : bounds[i + 1]].copy(), r.交易成本, r.成交数)
    assert len(frame) == len(SPLIT[tier]) * 12
    return frame


def base(source, code, phase):
    if source is None:
        anchor = settlement()[0]
        return [(a, b, delivery(v, anchor), w, on) for a, b, v, w, on, missing in calendar(code, phase)]
    col = GROUPS.index(code)
    return planned(source.months, phase, source.proposal["targets"][:, col], source.proposal["seen"][:, col])


def table(source, phase):
    a = base(source, REG, phase)
    b = base(source, KEEP, phase)
    assert len(a) == len(b) == 12
    schedules = [[] for _ in GRID]
    for first, second in zip(a, b, strict=True):
        left, right, view, w, enabled = first
        _, _, other, direct, available = second
        assert (
            first[:2] == second[:2]
            and view.panel.symbols == other.panel.symbols
            and np.array_equal(view.panel.open, other.panel.open)
        )
        assert not (available & ~enabled).any()
        common_clock = enabled & available
        for index, (x, y) in enumerate(GRID):
            used = enabled if index == 7 else common_clock
            planned_weights = (x * w + y * direct) / (x + y) if x * y else w if x else direct
            cut = planned_weights[958:-2][used]
            assert (
                np.isfinite(cut).all()
                and (abs(cut) <= 0.250001).all()
                and (abs(cut).sum(1) <= 1.000001).all()
            )
            schedules[index].append((left, right, view, planned_weights, used))
    return schedules


def run_path(schedule, phase, delay, rule, quotes):
    broker = Captured(delay, rule["scenario"]["costs"], quotes)
    broker.ends = {utc(a)[:7]: b for a, b, *_ in schedule}
    equity = 10000.0
    fees = 0.0
    actual = 0
    pieces = []
    shortages = 0
    actions = 0
    features = []
    error = 0.0
    for a, b, v, weights, active in schedule:
        ledger, trades, coins, held, by_coin, counts = simulate(
            v, rule, a, b, weights, active, broker, phase, equity
        )
        equity = ledger[-1][2]
        metrics = decompose(v, held, ledger, weights, active)
        np.testing.assert_allclose(by_coin.sum(1), metrics[:, 6], atol=1.0e-6, rtol=0.0)
        assert abs(math.fsum(coins.values()) - metrics[:, 6].sum()) < 1.0e-6
        fees += math.fsum(r[4] for r in trades)
        actual += len(trades)
        shortages += int(counts[6])
        actions += int(active.sum())
        error += float(counts[11])
        pieces.append(metrics)
        features.append((held * v.panel.open[960:], held * v.panel.close[960:]))
    data = np.vstack(pieces)
    assert abs(equity - 10000 - data[:, 6].sum()) < 1.0e-5 and actual == len(broker.records)
    value = dict(
        table=data,
        fees=fees,
        trades=actual,
        partial=broker.tally["部分"],
        skipped=broker.tally["未成交"],
        orders=actions,
        restricted=shortages,
        target=error,
    )
    return value, features, broker


def result(v):
    a = v["table"]
    path = a[:, 6]
    nav = 10000 + np.r_[0.0, path.cumsum()]
    assert np.isfinite(a).all() and abs(a[:, 3].sum() + a[:, 5].sum() + v["fees"]) < 1.0e-5
    if nav.min() <= 0:
        raise Shortfall("合计可平仓净值已耗尽")
    top = 100.0 * (1 - nav / np.maximum.accumulate(nav)).max()
    gross = a[:, 13]
    return [
        len(path),
        path.sum(),
        path.mean(),
        top,
        path.reshape(-1, 24).sum(1).min(),
        path.min(),
        a[:, 9].mean(),
        v["fees"],
        -a[:, 4].sum(),
        v["trades"],
        v["partial"],
        v["skipped"],
        gross.max(),
        (gross / nav[1:]).max(),
        int((gross > nav[1:] + 1.0e-6).sum()),
        v["orders"],
        v["restricted"],
        v["target"],
        *a[:, :6].mean(0),
    ], path


def combine(x, y, view, phase):
    actual, mark, venue = x
    next_order, leg, source = y
    both = {k: v + next_order[k] for k, v in actual.items()}
    overlap, blocked = common(venue, source)
    offset = 0.0
    simultaneous = 0.0
    highest = 0.0
    too_large = 0
    prior = 0.0
    for left, right, record in zip(mark, leg, view, strict=True):
        a, b, v, _, signals = record
        nominal = np.abs(left[0]) + np.abs(right[0])
        retained = np.abs(left[0] + right[0])
        combined = retained.sum(1)
        offset += float((nominal - retained).sum())
        simultaneous += float(nominal.sum())
        tick = np.flatnonzero(signals)
        if len(tick):
            ceilings = np.minimum(7500.0 * 0.98 * 0.25, v.volume[958 + tick] * 0.0025)
            ratio = retained[tick] / np.maximum(1.0e-8, ceilings)
            highest = max(highest, float(ratio.max()))
            too_large += int((ratio > 1.0 + 1.0e-7).sum())
        prior = max(prior, float(combined.max()))
    info, path = result(both)
    return (
        info,
        path,
        [overlap, blocked, too_large, highest, prior, simultaneous / len(path), offset / len(path)],
    )


def work(task):
    y, o, tier, pilot = task
    expected = prior(y, o, tier)
    source = history(y, o, tier, (REG, KEEP)) if y != 2022 else None
    quotes = prices if y == 2022 else source.quotes
    rule = config(REG, tier)
    assert (
        rule["lag_hours"] == 1 and not rule["reinvest"] and rule["scenario"] == config(KEEP, tier)["scenario"]
    )
    rows = []
    paths = []
    gaps = []
    conflicts = []
    bases = []
    for phase in range(6):
        schedules = table(source, phase)
        for lag in SPLIT[tier]:
            active = {}
            for version, title in enumerate(LABELS):
                tag = [y, o, tier, phase, lag, version, title]
                try:
                    if version < 8:
                        item = run_path(
                            schedules[version], phase, lag, dict(rule, capital=sum(GRID[version])), quotes
                        )
                        stats, net = result(item[0])
                        if version in (5, 6, 7):
                            active[version] = item
                    else:
                        left = 5 if version == 8 else 7
                        if set((left, 6)).difference(active):
                            raise Shortfall("未取得完整子策略账本")
                        stats, net, check = combine(active[left], active[6], schedules[left], phase)
                        conflicts.append([*tag, *check])
                except Shortfall as failure:
                    gaps.append([*tag, str(failure)])
                    if version in (6, 7):
                        raise
                    continue
                if version in (6, 7):
                    ref, fees, deals = expected[version, phase, lag]
                    np.testing.assert_allclose(net, ref, atol=1.0e-6, rtol=0.0)
                    assert abs(stats[7] - fees) < 1.0e-6 and stats[9] == deals
                    bases.append([*tag, float(abs(net - ref).max()), float(stats[7] - fees)])
                assert len(STATS.split()) == len(stats)
                rows.append([*tag, *stats])
                paths.append(net)
            if pilot:
                print("原始对照", len(bases), "异常", len(gaps), "数量约束", len(conflicts))
                return y, 1, len(rows), len(gaps)
        print(y, o, tier, phase, len(rows), len(gaps), flush=True)
    assert len(rows) + len(gaps) == len(SPLIT[tier]) * 6 * len(LABELS)
    location = FOLDER / f"{tier}-{y}-{o}"
    location.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, fields, data in [
        ("table", STATS, rows),
        ("missing", "问题", gaps),
        (
            "diagnostic",
            "同侧相同分钟 重复使用成交量 超过共同仓位限制 最高仓位限制比 合并后最高总持仓 分开平均持仓 相互抵消金额均值",
            conflicts,
        ),
        ("controls", "最大净收益差 成本差", bases),
    ]:
        f = location / (name + ".csv")
        cols = (COLUMNS + " " + fields).split()
        assert all(len(r) == len(cols) for r in data)
        write_csv(f, cols, data)
        outputs[f.name] = digest(f)
    track = location / "series.npz"
    if not track.exists():
        np.savez_compressed(track, net=np.stack(paths))
    else:
        with np.load(track, allow_pickle=False) as archive:
            np.testing.assert_allclose(archive["net"], np.stack(paths), atol=1.0e-8, rtol=0.0)
    outputs[track.name] = digest(track)
    frozen(
        location / "manifest.json",
        dict(
            design=POLICY,
            source=digest(Path(__file__)),
            engine=digest(SOURCE / "combine_volumes.py"),
            files=outputs,
            records=len(rows),
            failed=len(gaps),
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return y, o, len(rows), len(gaps)


def main(n, mode):
    assert digest(ROOT / "net-positions-budget.json") == POLICY and mode in ("pilot", "all") and 1 <= n <= 7
    scope = read(ROOT / "net-positions-budget.json")
    assert all(digest(Path(k)) == v for k, v in scope["sources"].items())
    assert tuple(scope["design"]["grid"]) == GRID[:5]
    if mode == "pilot":
        print(work((2022, 0, "pressure", True)))
        print(work((2024, 0, "regular", True)))
        return
    jobs = [(y, o, tier, False) for y, o in (*CASES, (2022, 0)) for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        counts = list(pool.map(work, jobs))
    print("总数", sum(v[2] for v in counts), sum(v[3] for v in counts))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
