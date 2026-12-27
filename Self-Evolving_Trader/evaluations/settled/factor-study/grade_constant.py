from pathlib import Path
import pandas as pd
import numpy as np
import math
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, SOURCE, CASES, validated, matches
from rebalance_report import bootstrap

HOME = ROOT / "preserve-sides"
RULE = "8061956da35dd2195a68115ffab7825511b6a499f954edceddf4ea081d44b72c"
CONTROL = {0: "regime-half"}
TERMS = ["方向", "选币", "仓位", "成本影响", "资金费影响", "平仓准备影响"]


def verify(y, o, t):
    key = HOME / f"{t}-{y}-{o}"
    saved = read(key / "completed.json")
    assert (
        digest(SOURCE / "constant_sides.py") == saved["code"]
        and digest(SOURCE / "loss_engine.py") == saved["prices"]
    )
    assert saved["plan"] == RULE and digest(ROOT / "strategy-routing" / f"{y}-{o}.json") == saved["inputs"]
    assert all(digest(key / k) == v for k, v in saved["files"].items())
    assert saved["target"] == digest(SOURCE / "side_targets.py")
    counters = pd.read_csv(key / "balances.csv")
    assert not counters.duplicated(["起点", "延迟", "版本", "月"]).any()
    assert max(counters.多头金额最大偏差.max(), counters.空头金额最大偏差.max()) < 1.0e-6
    assert counters[counters.版本 == 2].空头调整额.abs().max() < 1.0e-6
    assert counters[counters.版本 == 3].多头调整额.abs().max() < 1.0e-6
    a = pd.read_csv(key / "accounts.csv")
    assert len(counters) == 12 * int((a.版本 > 0).sum())
    c = pd.read_csv(key / "assets.csv")
    errors = pd.read_csv(key / "failed.csv")
    with np.load(key / "net.npz", allow_pickle=False) as f:
        pnl = f["pnl"]
    n = 18 if t == "regular" else 12
    assert (
        len(pnl) == len(a) == saved["rows"] and len(errors) == saved["gaps"] and len(a) + len(errors) == 8 * n
    )
    assert np.isfinite(pnl).all() and not a.duplicated(["版本", "起点", "延迟"]).any()
    assert a.情景.eq(t).all() and np.all((a.平均绝对净持仓 + 1.0e-7) >= abs(a.平均净持仓))
    nav = 10000.0 + np.column_stack((np.zeros(len(pnl)), pnl.cumsum(1)))
    assert nav.min() > 0.0
    matches(100 * (1 - nav / np.maximum.accumulate(nav, axis=1)).max(1), a.最大回撤)
    matches(pnl.sum(1), a.净收益)
    matches(pnl.mean(1), a.每小时)
    matches(a[TERMS].sum(1), a.每小时)
    matches(pnl.min(1), a.最差小时)
    matches(pnl.reshape(len(pnl), -1, 24).sum(2).min(1), a.最差日)
    matches(a.净收益 * 10000 / a.平均持仓 / a.小时, a.单位持仓收益)
    cols = ["起点", "延迟", "版本"]
    matches(c.groupby(cols).净收益.sum().reindex(a.set_index(cols).index), a.净收益)
    for category in (t, "direct"):
        base, _, original, failed, _ = validated(y, o, category)
        assert failed.empty
        for v, uid in CONTROL.items():
            sample = base[
                (base.策略 == uid) & (base.复投 == 0) & (base.费用 == t) & (base.启动 < 6)
            ].sort_values(["启动", "延迟秒"])
            if sample.empty:
                continue
            match = a[a.版本 == v].sort_values(["起点", "延迟"])
            assert len(match) == len(sample) == n
            matches(original[sample.index], pnl[match.index])
    return a, c, errors.values.tolist(), pnl, n, digest(key / "completed.json")


def year_results(y, o, t):
    a, c, errors, pnl, n, proof = verify(y, o, t)
    h = pnl.shape[1]
    clock = pd.date_range(f"{y}-01-01", periods=h // 24)
    groups = {i: g.sort_values(["起点", "延迟"]) for i, g in a.groupby("版本", sort=True) if len(g) == n}
    monthly = []
    results = []
    samples = {}
    for i, g in groups.items():
        parent = 0
        bound = groups[parent]
        matches(g[["起点", "延迟"]], bound[["起点", "延迟"]])
        path = pnl[g.index]
        ref = pnl[bound.index]
        delta = path - ref
        scores = delta.mean(0).reshape(-1, 24).sum(1)
        raw = path.mean(0).reshape(-1, 24).sum(1)
        samples[i] = scores
        series = pd.Series(scores).groupby(clock.month).sum()
        parts = pd.Series(raw).groupby(clock.month).sum()
        chip = c[c.版本 == i].groupby("合约").净收益.sum() / n
        previous = c[c.版本 == parent].groupby("合约").净收益.sum() / n
        effect = chip.subtract(previous, fill_value=0.0)
        matches(effect.sum() / h, delta.mean())
        prefix = [y, o, t, i, g.方案.iloc[0], parent]
        monthly.extend([*prefix, m, parts[m], series[m]] for m in range(1, 13))
        mean_movement = np.mean((g.调仓额.to_numpy() - bound.调仓额.to_numpy()) / h)

        def compare(mode):
            return None if mode not in groups else (path - pnl[groups[mode].index]).mean()

        values = [compare(1), compare(2), compare(3)]
        control = compare(6)
        cash = compare(7)
        results.append(
            [
                *prefix,
                n,
                h,
                path.mean(),
                delta.mean(),
                int((delta.mean(1) > 1.0e-8).sum()),
                int((series > 1.0e-8).sum()),
                g.最大回撤.mean(),
                g.最大回撤.mean() - bound.最大回撤.mean(),
                g.最大回撤.max(),
                g.最差日.min(),
                path.min(),
                g.平均持仓.mean(),
                g.平均绝对净持仓.mean(),
                g.单位持仓收益.mean(),
                mean_movement,
                *g[TERMS].mean().tolist(),
                chip.idxmax(),
                (raw.sum() - chip.max()) / h,
                (scores.sum() - effect.max()) / h,
                *values,
                control,
                cash,
            ]
        )
    return results, monthly, samples, errors, proof


def write_table(name, head, rows):
    def value(x):
        if x is None or pd.isna(x):
            return ""
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 8) or 0.0
        return x

    target = HOME / (name + ".csv")
    assert all(len(row) == len(head.split()) for row in rows)
    write(target, head.split(), [[value(x) for x in r] for r in rows])
    return target.name, digest(target)


def main():
    assert digest(ROOT / "preserve-sides.json") == RULE
    yearly = []
    monthly = []
    samples = {}
    errors = []
    receipts = {}
    for year, omit in CASES:
        for tier in ("regular", "pressure"):
            a, b, v, more, source = year_results(year, omit, tier)
            yearly.extend(a)
            monthly.extend(b)
            for k, q in v.items():
                samples[year, omit, tier, k] = q
            receipts[f"{tier}-{year}-{omit}"] = source
            errors.extend(more)
    head = "年 剔除LAB 情景 版本 方案 比较基准 "
    columns = (
        head
        + "路径 小时 每小时 增量 改善路径 改善月 平均回撤 回撤变化 最差回撤 最差日 最差小时 平均持仓 平均绝对净持仓 每万元持仓每小时 调仓额差额 "
        + " ".join(TERMS)
        + " 最大贡献 去首项收益 去首项增量 比双侧四分之一 比只调整多头 比只调整空头 比颠倒排名 比仅现有持仓"
    )
    df = pd.DataFrame(yearly, columns=columns.split())
    keep = [k for k, g in df.groupby("版本") if len(g) == 10]
    summary = []
    choices = []
    for tier in ("regular", "pressure"):
        for o in (0, 1):
            blocks = [
                np.stack([samples[y, o if y == 2026 else 0, tier, k] for k in keep])
                for y in range(2023, 2027)
            ]
            limits = bootstrap(blocks, 28)
            for k, band in zip(keep, limits, strict=True):
                x = df[(df.情景 == tier) & (df.版本 == k) & ((df.年 < 2026) | (df.剔除LAB == o))]

                def avg(field):
                    if not x[field].notna().all():
                        return None
                    return (x[field] * x.小时).sum() / x.小时.sum()

                matches(band[0], avg("增量"))
                summary.append(
                    [
                        tier,
                        o,
                        k,
                        x.方案.iloc[0],
                        avg("每小时"),
                        avg("增量"),
                        int((x.增量 > 1.0e-8).sum()),
                        int((x.每小时 > 0.0).sum()),
                        x.平均回撤.mean(),
                        x.回撤变化.max(),
                        x.最差回撤.max(),
                        x.最差日.min(),
                        avg("平均持仓"),
                        avg("平均绝对净持仓"),
                        avg("每万元持仓每小时"),
                        *[avg(v) for v in TERMS],
                        avg("去首项收益"),
                        avg("去首项增量"),
                        avg("比双侧四分之一"),
                        avg("比只调整多头"),
                        avg("比只调整空头"),
                        avg("比颠倒排名"),
                        avg("比仅现有持仓"),
                        *band[1:],
                    ]
                )
    for k in keep:
        if k in CONTROL:
            continue
        v = [r for r in summary if r[2] == k and not r[1]]
        g = df[df.版本 == k]
        absolute = min(r[4] for r in v)
        gain = min(r[5] for r in v)
        wins = min(r[6] for r in v)
        reserve = g[g.剔除LAB == 1].增量.min()
        maximum = g.回撤变化.max()
        checks = []
        if absolute <= 0:
            checks.append("净收益")
        if gain <= 0:
            checks.append("增量")
        if wins < 3:
            checks.append("改善年份")
        if reserve <= 0:
            checks.append("递补")
        if maximum > 1:
            checks.append("回撤")
        choices.append(
            [k, v[0][3], absolute, gain, wins, reserve, maximum, int(not checks), "、".join(checks)]
        )
    maincols = (
        "情景 剔除LAB 版本 方案 每小时 增量 改善年 盈利年 平均回撤 回撤变化上限 最差回撤 最差日 平均持仓 平均绝对净持仓 每万元持仓每小时 "
        + " ".join(TERMS)
        + " 去首项收益 去首项增量 比双侧四分之一 比只调整多头 比只调整空头 比颠倒排名 比仅现有持仓 28日下限 28日上限 同时比较下限"
    )
    files = dict(
        [
            write_table("annual", columns, yearly),
            write_table("months", head + "月 净收益 增量", monthly),
            write_table("summary", maincols, summary),
            write_table("errors", "年 剔除LAB 情景 起点 延迟 版本 方案 原因", errors),
            write_table(
                "criteria", "版本 方案 最低每小时 最低增量 改善年 递补增量 回撤变化上限 通过 待改善", choices
            ),
        ]
    )
    frozen(
        HOME / "manifest.json",
        dict(plan=RULE, report=digest(Path(__file__)), files=files, sources=receipts, errors=len(errors)),
    )
    print(len(yearly), len(summary), len(errors), [r[0] for r in choices if r[-2]])
    print([(r[2], round(r[4], 5), round(r[8], 3)) for r in summary if r[0] == "regular" and not r[1]])


if __name__ == "__main__":
    main()
