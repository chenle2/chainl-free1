from pathlib import Path
import sys
import math
import pandas as pd
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, CASES, SOURCE, validated, matches
from rebalance_report import bootstrap

BASE = ROOT / "gain-pullback"
PLAN = "17a59e26dcc03a9c3764fec353d476d89e155051bdab6c31b07fe723f90d223b"
KEYS = ["策略", "起点", "延迟", "方式"]


def load(y, o, t):
    summary = []
    triggers = []
    symbols = []
    missing = []
    proof = {}
    paths = []
    count = 18 if t == "regular" else 12
    for h in (0, 1):
        folder = BASE / f"{t}-{y}-{o}-{h}"
        review = read(folder / "verification.json")
        assert review["plan"] == PLAN and review["program"] == digest(SOURCE / "retracement_study.py")
        assert review["manifest"] == digest(ROOT / "strategy-routing" / f"{y}-{o}.json")
        assert review["engine"] == digest(SOURCE / "retracement_core.py")
        assert all(digest(folder / k) == v for k, v in review["files"].items())
        proof[folder.name] = digest(folder / "verification.json")
        positions = pd.read_csv(folder / "levels.csv")
        events = pd.read_csv(folder / "signal.csv")
        coins = pd.read_csv(folder / "assets.csv")
        errors = pd.read_csv(folder / "missing.csv")
        with np.load(folder / "net.npz", allow_pickle=False) as file:
            returns = file["pnl"]
        assert np.isfinite(returns).all() and len(returns) == len(positions) == review["paths"]
        assert len(errors) == review["failures"] and len(errors) + len(positions) == (count // 2) * sum(
            map(len, review["requested"].values())
        )
        assert (positions.起点 % 2 == h).all() and not positions.duplicated(KEYS).any()
        matches(positions.净收益, returns.sum(1))
        matches(positions.每小时, returns.mean(1))
        matches(positions.最差小时, returns.min(1))
        matches(positions.最差日, returns.reshape(len(returns), -1, 24).sum(2).min(1))
        matches(positions.净收益, coins.groupby(KEYS).净收益.sum().reindex(positions.set_index(KEYS).index))
        nav = 10000.0 + np.column_stack((np.zeros(len(returns)), returns.cumsum(1)))
        assert nav.min() > 0
        matches(positions.最大回撤, 100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1))
        assert (events.三十分钟收益率 >= 0.005 - 1.0e-9).all()
        assert (events.loc[events.方式 != 5, "回吐条件"] == 1).all()
        assert (events.loc[events.方式 == 0, "实际全部金额"].abs() < 1.0e-8).all()
        assert (events.实际全部金额 >= events.实际目标金额 - 1.0e-8).all()
        assert (events.loc[events.方式 == 6, "数量"] > 0).all() and (
            events.loc[events.方式 != 6, "数量"] < 0
        ).all()
        assert not events.duplicated(KEYS + ["动作时间"]).any()
        tally = events.groupby(KEYS).size().reindex(positions.set_index(KEYS).index, fill_value=0)
        matches(tally, positions.触发 - positions.风控优先 - positions.退出)
        filled = (
            events[events.实际全部金额 > 1.0e-8]
            .groupby(KEYS)
            .size()
            .reindex(positions.set_index(KEYS).index, fill_value=0)
        )
        matches(filled, positions.实际减仓)
        summary.append(positions)
        triggers.append(events)
        symbols.append(coins)
        missing.extend(errors.values.tolist())
        paths.append(returns)
    a = pd.concat(summary, ignore_index=True)
    c = pd.concat(symbols, ignore_index=True)
    g = pd.concat(triggers, ignore_index=True)
    n = np.vstack(paths)
    for kind in (t, "direct"):
        b, _, raw, errors, _ = validated(y, o, kind)
        assert not len(errors)
        for i, r in b[b.策略.isin(a.策略.unique()) & (b.费用 == t) & (b.复投 == 0) & (b.启动 < 6)].iterrows():
            ix = a.index[(a.策略 == r.策略) & (a.方式 == 0) & (a.起点 == r.启动) & (a.延迟 == r.延迟秒)]
            assert len(ix) == 1
            matches(n[ix[0]], raw[i])
    return a, c, g, n, missing, proof


def collect(y, o, t):
    a, c, events, paths, missing, proof = load(y, o, t)
    records = []
    dates = pd.date_range(f"{y}-01-01", periods=paths.shape[1] // 24)
    monthly = []
    drivers = []
    breakdown = []
    daily = {}
    h = paths.shape[1]
    for uid, f in a.groupby("策略", sort=True):
        original = f[f.方式 == 0].sort_values(["起点", "延迟"])
        before = paths[original.index]
        same = f[f.方式 == 3].sort_values(["起点", "延迟"])
        base_assets = c[(c.策略 == uid) & (c.方式 == 0)].groupby("合约").净收益.sum() / len(original)
        for variant, v in f.groupby("方式", sort=True):
            plan = v.sort_values(["起点", "延迟"])
            if len(plan) != len(original):
                continue
            matches(plan[["起点", "延迟"]], original[["起点", "延迟"]])
            net = paths[plan.index]
            difference = net - before
            matches(difference.mean(1), plan.增量)
            action = plan.方案.iloc[0]
            details = [y, o, t, uid, variant, action]
            phase_total = difference.mean(0).reshape(-1, 24).sum(1)
            daily[uid, variant] = phase_total
            periods = pd.Series(phase_total).groupby(dates.month).sum()
            monthly.extend([*details, int(k), float(q)] for k, q in periods.items())
            components = c[(c.策略 == uid) & (c.方式 == variant)].groupby("合约").净收益.sum() / len(plan)
            changes = components.subtract(base_assets, fill_value=0.0)
            matches(changes.sum(), difference.sum() / len(plan))
            drivers.extend([*details, coin, amount] for coin, amount in changes.items())
            selected = events[(events.策略 == uid) & (events.方式 == variant)]
            times = len(selected[["动作时间", "目标合约"]].drop_duplicates())
            ref = original if len(same) != len(plan) else same
            aligned = net - paths[ref.index]
            comparator = None if len(same) != len(plan) else aligned.mean()

            def gain(col):
                return plan[col].mean() - original[col].mean()

            fee = gain("综合交易成本") / h
            funds = gain("资金费") / h
            offset = difference.mean() + fee + funds
            loss = difference[before < 0].sum() / difference.size
            opportunity = difference[before >= 0].sum() / difference.size
            matches(loss + opportunity, difference.mean())
            records.append(
                [
                    *details,
                    len(plan),
                    h,
                    net.mean(),
                    difference.mean(),
                    comparator,
                    int((difference.mean(1) > 1.0e-8).sum()),
                    plan.最大回撤.mean(),
                    gain("最大回撤"),
                    plan.最大回撤.max(),
                    plan.最差日.min(),
                    net.min(),
                    plan.平均持仓.mean(),
                    gain("平均持仓"),
                    gain("调仓额") / h,
                    fee,
                    funds,
                    offset,
                    loss,
                    opportunity,
                    times,
                    int(plan.实际减仓.sum()),
                    plan.减仓金额.sum(),
                    int((periods > 1.0e-8).sum()),
                    changes.idxmax(),
                    changes.max() / h,
                    (changes.sum() - changes.max()) / h,
                ]
            )
            if not variant:
                continue
            for i, idx in enumerate(plan.index):
                row = plan.loc[idx]
                signals = selected[(selected.延迟 == row.延迟) & (selected.起点 == row.起点)]
                if not len(signals):
                    continue
                indices = np.array(
                    (pd.to_datetime(signals.动作时间, utc=True) - pd.Timestamp(f"{y}-01-01", tz="UTC"))
                    / pd.Timedelta(hours=1),
                    dtype=int,
                )
                assert len(np.unique(indices)) == len(indices)
                upcoming = indices[:, None] + np.arange(5)
                valid = upcoming < h
                days = np.array(dates.month.repeat(24))
                valid &= days[np.minimum(h - 1, upcoming)] == days[indices, None]
                code = signals.续仓.to_numpy()
                present = signals.实际全部金额.to_numpy() > 1.0e-8
                for existing in (0, 1):
                    active = (code == existing) & present
                    if not active.any():
                        continue
                    mask = valid & active[:, None]
                    parts = difference[i, upcoming[mask]]
                    breakdown.append(
                        [
                            *details,
                            int(row.起点),
                            int(row.延迟),
                            existing,
                            int(active.sum()),
                            int(mask.sum()),
                            parts.sum(),
                            parts.sum() / active.sum(),
                        ]
                    )
    return records, monthly, drivers, breakdown, daily, missing, proof


def write_file(t, name, cols, table):
    file = BASE / (t + "-" + name + ".csv")

    def norm(x):
        if x is None or pd.isna(x):
            return ""
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 9) or 0.0
        return x

    assert all(len(r) == len(cols.split()) for r in table)
    write(file, cols.split(), [[norm(v) for v in r] for r in table])
    return file.name, digest(file)


def main(t):
    assert t in ("regular", "pressure") and digest(ROOT / "gain-pullback.json") == PLAN
    rows = []
    calendar = []
    coins = []
    distribution = []
    paths = {}
    errors = []
    signatures = {}
    for y, o in CASES:
        a, m, c, d, values, miss, files = collect(y, o, t)
        rows.extend(a)
        calendar.extend(m)
        coins.extend(c)
        distribution.extend(d)
        errors.extend(miss)
        signatures.update(files)
        for key, vector in values.items():
            paths[(y, o, *key)] = vector
    prefix = "年 剔除LAB 情景 策略 方式 方案 "
    annual = (
        prefix
        + "路径 小时 每小时 增量 相对分散减仓 改善路径 平均回撤 回撤变化 最差回撤 最差日 最差小时 平均持仓 持仓差额 调仓额差额 成本变化 资金费变化 价格变化 原亏损变化 原持平盈利变化 触发时点 实际减仓次数 减仓额 改善月 最大贡献合约 首项增量 去首项增量"
    )
    table = pd.DataFrame(rows, columns=annual.split())
    totals = []
    selection = []
    passed = {s: [] for s in read(ROOT / "gain-pullback.json")["population"]}
    for uid, g in table.groupby("策略", sort=True):
        variants = sorted(k for k, sub in g.groupby("方式") if len(sub) == 5)
        assert variants[0] == 0
        for replace in (0, 1):
            samples = [
                np.stack([paths[y, replace if y == 2026 else 0, uid, v] for v in variants])
                for y in range(2023, 2027)
            ]
            bounds = bootstrap(samples, 7) if len(variants) > 1 else [(0.0, 0.0, 0.0, 0.0)]
            for v, band in zip(variants, bounds, strict=True):
                active = g[(g.方式 == v) & ((g.年 < 2026) | (g.剔除LAB == replace))]

                def avg(k):
                    if active[k].isna().any():
                        return None
                    return (active[k] * active.小时).sum() / active.小时.sum()

                matches(band[0], avg("增量"))
                totals.append(
                    [
                        t,
                        uid,
                        v,
                        active.方案.iloc[0],
                        replace,
                        avg("每小时"),
                        band[0],
                        avg("相对分散减仓"),
                        int((active.增量 > 1.0e-8).sum()),
                        active.平均回撤.mean(),
                        active.回撤变化.max(),
                        active.最差回撤.max(),
                        active.最差日.min(),
                        avg("平均持仓"),
                        avg("成本变化"),
                        avg("资金费变化"),
                        avg("价格变化"),
                        avg("原亏损变化"),
                        avg("原持平盈利变化"),
                        active.改善月.sum(),
                        active.触发时点.sum(),
                        avg("去首项增量"),
                        *band[1:],
                    ]
                )
        for item in [row for row in totals if row[1] == uid and row[2] != 0 and row[4] == 0]:
            v = item[2]
            block = g[g.方式 == v]
            alt = block[block.剔除LAB == 1].增量.min()
            risk = block.回撤变化.max()
            admit = item[6] > 0 and item[8] >= 3 and alt > 0 and risk <= 1.0
            if admit:
                passed[uid].append(int(v))
            selection.append(
                [
                    t,
                    uid,
                    v,
                    item[3],
                    item[6],
                    item[8],
                    alt,
                    risk,
                    int(admit),
                    int(admit and v == 1 and item[7] is not None and item[7] > 0),
                ]
            )
    fields = "情景 策略 方式 方案 剔除LAB 每小时 增量 相对分散减仓 改善年 平均回撤 最大回撤变化 最差回撤 最差日 平均持仓 成本变化 资金费变化 价格变化 原亏损变化 原持平盈利变化 改善月 触发时点 去首项增量 七日下限 七日上限 同时比较下限"
    hashes = dict(
        [
            write_file(t, "annual", annual, rows),
            write_file(t, "summary", fields, totals),
            write_file(
                t,
                "constraints",
                "情景 策略 方式 方案 增量 改善年 递补增量 回撤最大变化 达标 支持选择性减仓",
                selection,
            ),
            write_file(t, "months", prefix + "月 净收益差", calendar),
            write_file(t, "assets", prefix + "合约 增量", coins),
            write_file(
                t, "five-hour", prefix + "起点 延迟 续仓 次数 小时 当段净增量 每次观察增量", distribution
            ),
            write_file(t, "missing", "年 剔除LAB 情景 策略 起点 延迟 方式 方案 问题", errors),
        ]
    )
    frozen(
        BASE / (t + "-results.json"),
        dict(
            plan=PLAN,
            source=digest(Path(__file__)),
            admitted=passed,
            files=hashes,
            parents=signatures,
            missing=len(errors),
        ),
    )
    print(t, len(rows), len(totals), len(errors), passed)
    print(
        [
            (item[1], round(item[6], 5), item[8], round(item[10], 4))
            for item in totals
            if item[2] == 1 and item[4] == 0
        ]
    )


if __name__ == "__main__":
    main(sys.argv[1])
