from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, CASES, SOURCE, validated, matches
from rebalance_report import bootstrap

PLAN = "2fa5f685d4d5ef45a5e06574c98e24184296a9cb140cf4deb914f4ea1c76c652"
HOME = ROOT / "complete-anchors"
LABEL = ("base-relative", "regime-half")


def extension(y, o):
    baseline, _, anchor, failed, prior = validated(y, o, "regular")
    assert failed.empty
    rows = []
    prices = []
    assets = []
    proofs = {}
    overlap = []
    failures = []
    cache = None
    shared = None
    for half in (0, 1):
        d = HOME / f"{y}-{o}-{half}"
        facts = read(d / "verified.json")
        assert facts["method"] == PLAN and facts["source"] == digest(SOURCE / "extended_clock.py")
        assert facts["baseline"] == prior and digest(SOURCE / "paired_engine.py") == facts["engine"]
        assert all(digest(d / k) == v for k, v in facts["files"].items())
        proofs[d.name] = digest(d / "verified.json")
        a = pd.read_csv(d / "summary.csv")
        c = pd.read_csv(d / "assets.csv")
        cmp = pd.read_csv(d / "compare.csv")
        missing = pd.read_csv(d / "missing.csv")
        failures.extend(missing.values.tolist())
        assert (
            len(a) + len(missing) == 216 and len(a) == facts["completed"] and len(missing) == facts["failed"]
        )
        assert len(cmp) == 36 * 12 * 2 and (a.起点 % 2 == half).all()
        with np.load(d / "paths.npz", allow_pickle=False) as f:
            net = f["net"]
            later = f["later"]
        assert np.isfinite(net).all() and len(net) == len(a)
        if shared is None:
            shared = later
        np.testing.assert_array_equal(shared, later)
        with np.load(d / "weights.npz", allow_pickle=False) as f:
            target = f["targets"]
            active = f["live"]
        assert target.shape == (36, 2, len(later) // 6, 20)
        assert active.shape == (36, len(later) // 6)
        assert (
            np.isfinite(target).all() and abs(target).sum(3).max() < 1.000001 and abs(target).max() < 0.250001
        )
        if cache is None:
            cache = np.zeros((72, *target.shape[1:]))
        cache[half::2] = target
        for i in range(36):
            n = 72 + 2 * i + half
            assert int(active[i].sum()) == len(later) // 6 - 12 * (n // 6)
            assert (a[a.起点 == n].首轮调仓总数 == active[i].sum()).all()
        matches(net.mean(1), a.每小时)
        matches(net.sum(1), a.净收益)
        matches(net[:, later].mean(1), a["144小时后每小时"])
        matches(net[:, ~later].mean(1), a.前144小时每小时)
        matches(net.reshape(len(a), -1, 24).sum(2).min(1), a.最差日)
        nav = 10000.0 + np.column_stack((np.zeros(len(a)), net.cumsum(1)))
        assert nav.min() > 0
        matches(100.0 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
        keys = ["账户", "起点", "延迟"]
        assert not a.duplicated(keys).any()
        matches(c.groupby(keys).净收益.sum().reindex(a.set_index(keys).index), a.净收益)
        assert (a.起点 >= 72).all() and len(baseline) == len(anchor)
        rows.append(a)
        prices.append(net)
        assets.append(c)
        overlap.append(cmp)
    return (
        pd.concat(rows, ignore_index=True),
        np.vstack(prices),
        pd.concat(assets, ignore_index=True),
        pd.concat(overlap, ignore_index=True),
        proofs,
        failures,
        cache,
        shared,
    )


def confirmed(y, o):
    from slow_review import confirmed as previous

    original, early, assets, _, cert, miss, first, earlier = previous(y, o)
    more, late, additions, checks, info, gaps, last, mask = extension(y, o)
    assert len(early) == len(late) == 432 and not miss and not gaps
    assert np.all(~mask | earlier)
    original = original.copy()
    original["144小时后每小时"] = early[:, mask].mean(1)
    original["前144小时每小时"] = early[:, ~mask].mean(1)
    combined = pd.concat((original, more), ignore_index=True)
    assert not combined.duplicated(["账户", "起点", "延迟"]).any()
    return (
        combined,
        np.vstack([early, late]),
        pd.concat([assets, additions], ignore_index=True),
        checks,
        {**info, **{"initial-" + k: v for k, v in cert.items()}},
        [],
        np.concatenate([first, last], axis=0),
        mask,
    )


def compare(y, o):
    a, net, coins, match, record, failures, weights, shared = confirmed(y, o)
    assert not failures, "先处理未完成的路径"
    h = net.shape[1]
    mask = shared.reshape(-1, 6).all(1)
    rows = []
    clocks = []
    names = []
    offsets = []
    daily = []
    dates = pd.date_range(f"{y}-01-01", periods=h // 24)
    primary = a[a.账户 == LABEL[0]].sort_values(["起点", "延迟"])
    candidate = a[a.账户 == LABEL[1]].sort_values(["起点", "延迟"])
    matches(primary[["起点", "延迟"]], candidate[["起点", "延迟"]])
    gap = net[candidate.index] - net[primary.index]
    for uid in LABEL:
        group = a[a.账户 == uid]
        checks = match[match.账户 == uid]
        names.append(
            [
                y,
                o,
                uid,
                checks.同时点.sum(),
                checks.有差异.sum(),
                checks.预热后时点.sum(),
                checks.预热后差异.sum(),
                checks.预热后最大差异.max(),
            ]
        )
        for fast in range(6):
            cube = weights[fast::6, LABEL.index(uid)][:, mask, :]
            spread = abs(cube - cube.mean(axis=0)).sum(2)
            changed = np.ptp(cube, axis=0).max(1) > 1.0e-8
            part = group[group.起点 % 6 == fast].groupby("起点", sort=True)
            income = part.每小时.mean()
            continuation = part["144小时后每小时"].mean()
            offsets.append(
                [
                    y,
                    o,
                    uid,
                    fast,
                    len(changed),
                    int(changed.sum()),
                    spread.mean(),
                    income.min(),
                    income.max(),
                    continuation.min(),
                    continuation.max(),
                ]
            )
    for n in range(144):
        sample = primary[primary.起点 == n]
        after = candidate[candidate.起点 == n]
        assert len(sample) == len(after) == 3
        delta = net[after.index].mean(0) - net[sample.index].mean(0)
        clocks.append(
            [
                y,
                o,
                n,
                n % 6,
                n // 6,
                sample.每小时.mean(),
                after.每小时.mean(),
                delta.mean(),
                sample["144小时后每小时"].mean(),
                after["144小时后每小时"].mean(),
                delta[shared].mean(),
                sample.最大回撤.mean(),
                after.最大回撤.mean(),
                after.最差日.min(),
            ]
        )
    for label, where in [
        ("共同六个起点", primary.起点 < 6),
        ("全部起点", primary.起点 < 144),
        ("与本轮相同", primary.起点 == 50),
    ]:
        pick = where.to_numpy()
        before = primary[pick]
        after = candidate[pick]
        block = gap[pick].mean(0)
        days = block.reshape(-1, 24).sum(1)
        daily.append(days)
        by_month = pd.Series(days).groupby(dates.month).sum()
        increments = gap[pick].mean(1)
        origins = coins[coins.起点.isin(before.起点)]
        grouped = origins.groupby(["账户", "合约"]).净收益.sum() / len(before)
        changes = grouped.loc[LABEL[1]].subtract(grouped.loc[LABEL[0]], fill_value=0.0)
        matches(changes.sum(), block.sum())
        rows.append(
            [
                y,
                o,
                label,
                h,
                len(before),
                before.每小时.mean(),
                after.每小时.mean(),
                block.mean(),
                block[shared].mean(),
                block[~shared].mean(),
                int((increments > 1.0e-7).sum()),
                int((by_month > 1.0e-7).sum()),
                after.最大回撤.mean(),
                after.最大回撤.mean() - before.最大回撤.mean(),
                after.最大回撤.max(),
                after.最差日.min(),
                after.交易成本.mean() / h - before.交易成本.mean() / h,
                after.资金费.mean() / h - before.资金费.mean() / h,
                changes.idxmax(),
                changes.max() / h,
                (block.sum() - changes.max()) / h,
            ]
        )
    return record, rows, clocks, names, offsets, np.stack(daily)


def save(name, keys, rows):
    path = HOME / (name + ".csv")

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    assert all(len(r) == len(keys.split()) for r in rows)
    write(path, keys.split(), [[clean(v) for v in r] for r in rows])
    return path.name, digest(path)


def run():
    assert digest(ROOT / "complete-anchors.json") == PLAN
    records = {}
    rows = []
    details = []
    match = []
    phases = []
    data = {}
    for y, o in CASES:
        receipt, r, d, m, f, days = compare(y, o)
        records.update(receipt)
        rows.extend(r)
        details.extend(d)
        match.extend(m)
        phases.extend(f)
        data[y, o] = np.vstack((np.zeros(days.shape[1]), days))
    fields = "年 剔除LAB 范围 小时 路径 原组合每小时 候选每小时 增量 144小时后增量 前144小时增量 改善路径 改善月 平均回撤 回撤变化 最大回撤 最差日 成本增量 资金费增量 首项合约 首项增量 去首项增量"
    tab = pd.DataFrame(rows, columns=fields.split())
    total = []
    for omit in (0, 1):
        blocks = [data[y, omit if y == 2026 else 0] for y in (2023, 2024, 2025, 2026)]
        estimates = bootstrap(blocks, 28)
        for j, kind in enumerate(("共同六个起点", "全部起点", "与本轮相同"), 1):
            g = tab[(tab.范围 == kind) & ((tab.年 < 2026) | (tab.剔除LAB == omit))]

            def avg(k):
                return (g[k] * g.小时).sum() / g.小时.sum()

            post = g.小时 - 144 * 12
            gain = (g["144小时后增量"] * post).sum() / post.sum()
            matches(avg("增量"), estimates[j][0])
            total.append(
                [
                    omit,
                    kind,
                    avg("原组合每小时"),
                    avg("候选每小时"),
                    avg("增量"),
                    gain,
                    g.路径.sum(),
                    g.改善路径.sum(),
                    g.改善月.sum(),
                    g.平均回撤.mean(),
                    g.回撤变化.mean(),
                    g.最大回撤.max(),
                    avg("去首项增量"),
                    *estimates[j][1:],
                ]
            )
    versions = dict(
        [
            save(
                "comparison",
                "剔除LAB 范围 原组合 候选 增量 144小时后增量 路径 改善路径 改善月 平均回撤 回撤变化 最差回撤 去首项增量 28天下限 28天上限 同时比较下限",
                total,
            ),
            save("annual", fields, rows),
            save(
                "starts",
                "年 剔除LAB 起点 六小时相位 慢速组 原组合 候选 增量 原组合月初144小时后 候选月初144小时后 共同期增量 原组合回撤 候选回撤 候选最差日",
                details,
            ),
            save(
                "period", "年 剔除LAB 账户 对照次数 初期和后期不同 预热后次数 预热后不同 最大权重偏差", match
            ),
            save(
                "offsets",
                "年 剔除LAB 账户 快速组 共同期时点 组合不同数 绝对偏差均值 原始最低 原始最高 共同期最低 共同期最高",
                phases,
            ),
        ]
    )
    frozen(
        HOME / "summary.json", dict(rule=PLAN, author=digest(Path(__file__)), inputs=records, files=versions)
    )
    print(len(details), sum(q[6] for q in match))
    print([(r[0], r[1], round(r[3], 5), round(r[4], 5), round(r[5], 5)) for r in total])


if __name__ == "__main__":
    run()
