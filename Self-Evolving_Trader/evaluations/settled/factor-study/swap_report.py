import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from family_review import ROOT, SOURCE, CASES, validated, matches

HOME = ROOT / "replacement-evidence"
RULE = "c441da6aa7407a1719df2ce040fb5bfc4c88361b50a26115f5567da6090cb0b0"
KEY = ["年", "剔除LAB", "策略", "起点", "动作时间", "条件", "原有", "替代"]


def verify(y, o, tier):
    f = HOME / f"{tier}-{y}-{o}"
    manifest = read(f / "report.json")
    assert all(digest(f / k) == v for k, v in manifest["files"].items())
    assert manifest["rule"] == RULE and manifest["code"] == digest(SOURCE / "replacement_episode.py")
    assert manifest["engine"] == digest(SOURCE / "exchange_order.py")
    folder = HOME / f"{y}-{o}"
    assert manifest["feed"] == digest(folder / "evidence.json")
    marker = read(folder / "evidence.json")
    assert marker["program"] == digest(SOURCE / "substitute_inputs.py") and all(
        digest(folder / k) == v for k, v in marker["files"].items()
    )
    signals = pd.read_csv(folder / "decisions.csv").rename(columns={"方案": "条件"})
    rows = pd.read_csv(f / "trades.csv")
    gaps = pd.read_csv(f / "gaps.csv")
    original = pd.read_csv(f / "matched.csv")
    assert len(rows) == manifest["rows"] and len(gaps) == manifest["gaps"]
    assert not signals.duplicated(KEY).any()
    grid = KEY + ["延迟"]
    assert not rows.duplicated([*grid, "动作"]).any()
    expected = (0, 60, 180) if tier == "regular" else (180, 600)
    assert len(original) == 12 * len(expected)
    planned = signals[KEY].merge(pd.DataFrame({"延迟": expected}), how="cross").set_index(grid)
    actual = pd.concat([rows.loc[rows.动作 == 0, grid], gaps[grid]], ignore_index=True).set_index(grid)
    assert not actual.index.has_duplicates and planned.sort_index().index.equals(actual.sort_index().index)
    reference, _, _, failed, origin = validated(y, o, "direct")
    assert failed.empty and origin == manifest["benchmark"]
    ledger = reference[
        (reference.费用 == tier) & (reference.启动 < 6) & reference.策略.isin(original.策略.unique())
    ]
    assert len(ledger) == len(original)
    ledger = ledger.sort_values(["策略", "启动", "延迟秒"])
    original = original.sort_values(["策略", "起点", "延迟"])
    matches(ledger.净收益, original.净收益)
    matches(ledger.成交笔数, original.原账户成交)
    arms = [rows[rows.动作 == k].set_index(grid).sort_index() for k in range(4)]
    scheduled, half, flat, swap = arms
    for p in arms:
        assert p.index.equals(scheduled.index)
        matches(p.后续三小时净收益 - scheduled.后续三小时净收益, p.相对保持)
        matches(p.相对价格, scheduled.相对价格)
        matches(p.原持仓额, scheduled.原持仓额)
        assert (p.原持仓额 > 0).all()
    primary = swap.copy()
    primary["比减半"] = swap.相对保持 - half.相对保持
    primary["比退出"] = swap.相对保持 - flat.相对保持
    primary["减半相对保持"] = half.相对保持
    primary["退出相对保持"] = flat.相对保持
    primary["回撤变化"] = swap.最大回撤 - scheduled.最大回撤
    primary["价格增量"] = swap.相对保持 + swap.交易成本差 + swap.资金费差 + swap.退出准备差
    primary["全部成交"] = (swap.状态 == "完成").astype(int)
    primary["有新仓"] = (swap.实际新仓 > 0).astype(int)
    primary["原仓未平"] = swap.原仓未平.astype(int)
    primary["新仓金额误差"] = swap.实际新仓 - swap.平仓额
    assert (swap.新开上限 <= swap.平仓额 + 1.0e-7).all()
    assert (swap.计划新仓 <= swap.新开上限 + 1.0e-6).all()
    stamps = primary.index.get_level_values("动作时间")
    started = pd.to_datetime(stamps, utc=True).astype("datetime64[ns, UTC]").astype("int64") // 1000000000
    live = swap.实际新仓 > 0
    elapsed = swap.后一笔UTC秒.to_numpy() - started.to_numpy()
    delays = primary.index.get_level_values("延迟").to_numpy()
    assert np.all(elapsed[live] > delays[live]) and np.all(elapsed[live] <= delays[live] + 900)
    primary["首次开仓延迟"] = elapsed
    primary["报告数"] = 1
    totals = primary.reset_index().groupby(KEY, sort=True)
    fields = [
        "相对价格",
        "相对保持",
        "比减半",
        "比退出",
        "减半相对保持",
        "退出相对保持",
        "回撤变化",
        "价格增量",
        "交易成本差",
        "资金费差",
        "退出准备差",
        "延续空头",
        "已知首两小时损益",
        "原持仓额",
        "平仓额",
        "新开上限",
        "计划新仓",
        "实际新仓",
        "全部成交",
        "有新仓",
        "原仓未平",
        "首次开仓延迟",
        "新仓金额误差",
    ]
    events = totals[fields].mean()
    events["参与延迟数"] = totals.size()
    events = events.reset_index()
    assert (events.参与延迟数 <= len(expected)).all()
    excluded = [
        (y, o, key, condition, kind, count)
        for (key, condition, kind), count in gaps.groupby(["策略", "条件", "原因"]).size().items()
    ]
    coverage = []
    for (uid, condition), g in swap.reset_index().groupby(["策略", "条件"]):
        desired = signals[(signals.策略 == uid) & (signals.条件 == condition)]
        missing = gaps[(gaps.策略 == uid) & (gaps.条件 == condition)]
        assert len(g) + len(missing) == len(desired) * len(expected)
        coverage.append(
            [
                y,
                o,
                uid,
                condition,
                len(desired),
                len(g),
                len(missing),
                int((g.状态 == "完成").sum()),
                int((g.状态 == "部分").sum()),
                int((g.实际新仓 <= 0).sum()),
                int((g.实际新仓 > g.新开上限 + 1.0e-6).sum()),
                (g.实际新仓 - g.新开上限).max(),
            ]
        )
    return events, excluded, coverage, digest(f / "report.json")


def bounds(g, rng):
    dates = pd.to_datetime(g.动作时间, utc=True).dt.floor("D")
    daily = g[["相对保持", "比退出", "比减半"]].copy()
    daily["n"] = 1.0
    days = daily.groupby(dates).sum().sort_index()
    if len(days) < 5:
        return [None] * 6
    panel = days.reindex(pd.date_range(days.index.min(), days.index.max(), freq="D"), fill_value=0.0).values
    n = len(panel)
    choices = rng.integers(0, n, size=(2500, (n + 6) // 7))
    schedule = ((choices[:, :, None] + np.arange(7)) % n).reshape(len(choices), -1)[:, :n]
    batch = np.column_stack([panel[schedule, k].sum(1) for k in range(4)])
    good = batch[batch[:, -1] > 0]
    return np.quantile(good[:, :3] / good[:, 3:], [0.025, 0.975], axis=0).T.flatten().tolist()


def save(tier, name, cols, rows):
    file = HOME / f"{tier}-{name}.csv"

    def clean(v):
        if v is None or pd.isna(v):
            return ""
        if isinstance(v, (np.floating, float)):
            assert math.isfinite(v)
            return round(float(v), 9) or 0.0
        return v

    assert all(len(r) == len(cols.split()) for r in rows)
    write(file, cols.split(), [[clean(x) for x in r] for r in rows])
    return file.name, digest(file)


def main(tier):
    assert digest(ROOT / "replacement-evidence.json") == RULE
    bundle = []
    gaps = []
    coverage = []
    audits = {}
    for y, o in CASES:
        frame, issues, participants, proof = verify(y, o, tier)
        bundle.append(frame)
        gaps.extend(issues)
        coverage.extend(participants)
        audits[f"{y}-{o}"] = proof
    data = pd.concat(bundle, ignore_index=True)
    all_years = data[data.剔除LAB == 0].copy()
    all_years["年"] = 0
    summary = []
    uncertainty = []
    detailed = []
    rng = np.random.default_rng(796015)
    for k, g in pd.concat((data, all_years), ignore_index=True).groupby(
        ["年", "剔除LAB", "策略", "条件"], sort=True
    ):
        if k[0] == 0:
            by_coin = g.groupby("原有").相对保持.agg(["size", "mean", "sum"])
            detailed.extend(
                [*k, s, int(row["size"]), row["mean"], row["sum"]] for s, row in by_coin.iterrows()
            )
        for label, d in [
            ("全体", g),
            ("原仓亏损", g[g.已知首两小时损益 < 0]),
            ("原仓盈利或持平", g[g.已知首两小时损益 >= 0]),
            ("延续", g[g.延续空头 == 1]),
            ("新开", g[g.延续空头 == 0]),
            ("全部成交", g[g.全部成交 == 1]),
        ]:
            if not len(d) or (k[3] != 0 and label != "全体"):
                continue
            days = d.动作时间.str[:10]
            dayweighted = d.相对保持.groupby(days).mean().mean()
            best = d.groupby("原有").相对保持.sum().idxmax()
            other = d.相对保持[d.原有 != best].mean()
            summary.append(
                [
                    *k,
                    label,
                    len(d),
                    days.nunique(),
                    d.原有.nunique(),
                    d.替代.nunique(),
                    d.相对价格.mean(),
                    d.相对保持.mean(),
                    d.比减半.mean(),
                    d.比退出.mean(),
                    d.减半相对保持.mean(),
                    d.退出相对保持.mean(),
                    d.相对保持.median(),
                    (d.相对保持 > 0).mean(),
                    d.回撤变化.mean(),
                    d.价格增量.mean(),
                    d.交易成本差.mean(),
                    d.资金费差.mean(),
                    d.退出准备差.mean(),
                    dayweighted,
                    best,
                    other,
                    d.实际新仓.mean(),
                    d.平仓额.mean(),
                    (d.有新仓 < 1).sum(),
                ]
            )
            if k[0] == 0 and k[3] == 0:
                uncertainty.append([*k, label, *bounds(d, rng)])
    head = "年 剔除LAB 策略 条件 "
    cols = (
        head
        + "样本组 样本数 日期数 原币数 替代币数 原相对价格 比保持 比减半 比退出 减半增量 退出增量 比保持中位数 胜保持 回撤变化 价格增量 成本增加 资金费变化 退出准备变化 按日等权增量 最有利原币 去掉最有利后 新开额 闭仓额 部分延迟未开仓的事件数"
    )
    tab = pd.DataFrame(summary, columns=cols.split())
    primary = tab[(tab.条件 == 0) & (tab.样本组 == "全体")]
    choices = []
    for uid, rows in primary.groupby("策略"):
        regular = rows[(rows.剔除LAB == 0) & (rows.年 > 0)]
        years = int(((regular.比保持 > 0) & (regular.比退出 > 0)).sum())
        rest = rows[rows.剔除LAB == 1]
        passed = years >= 3 and len(rest) == 1 and rest.比保持.min() > 0 and rest.比退出.min() > 0
        choices.append([uid, years, rest.比保持.mean(), rest.比退出.mean(), int(passed)])
    files = dict(
        [
            save(tier, "outcomes", cols, summary),
            save(tier, "event", " ".join(data.columns), data.values.tolist()),
            save(
                tier,
                "intervals",
                head + "样本组 不动下限 不动上限 平仓下限 平仓上限 减半下限 减半上限",
                uncertainty,
            ),
            save(tier, "exclusions", head + "原因 数量", gaps),
            save(
                tier,
                "coverage",
                head + "信号 订单复算 缺失 充分成交 部分成交 未新开 新开成交额超过委托估计次数 最高超出额",
                coverage,
            ),
            save(tier, "selection", "策略 改善年数 递补比保持 递补比退出 通过", choices),
            save(tier, "coins", head + "原合约 次数 平均 净和", detailed),
        ]
    )
    frozen(
        HOME / f"{tier}-summary.json",
        dict(
            rule=RULE,
            program=digest(Path(__file__)),
            files=files,
            checks=audits,
            admitted=[r[0] for r in choices if r[-1]],
        ),
    )
    print(tier, len(data), len(summary), choices)
    print(
        primary[primary.年 == 0][["策略", "样本数", "日期数", "比保持", "比减半", "比退出"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(sys.argv[1])
