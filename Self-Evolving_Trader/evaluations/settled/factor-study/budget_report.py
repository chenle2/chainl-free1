from pathlib import Path
import math
import pandas as pd
import numpy as np
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from family_review import SOURCE, ROOT, CASES, validated, matches
from rebalance_report import bootstrap

HOME = ROOT / "growth-budget"
RULE = "8616c04991f542498526bef7e9780ec8efb6e57bab0d538f6f44ffaccef925a0"


def load(y, o, t):
    folder = HOME / f"{t}-{y}-{o}"
    receipt = folder / "verified.json"
    proof = read(receipt)
    assert (
        proof["plan"] == RULE
        and proof["source"] == digest(SOURCE / "growth_budget.py")
        and proof["method"] == digest(SOURCE / "budget_core.py")
    )
    assert proof["parent"] == digest(ROOT / "strategy-routing" / f"{y}-{o}.json")
    assert all(digest(folder / k) == v for k, v in proof["files"].items())
    errors = pd.read_csv(folder / "errors.csv")
    a = pd.read_csv(folder / "results.csv")
    c = pd.read_csv(folder / "coins.csv")
    indices = ["账户", "起点", "延迟", "策略"]
    assert not a.duplicated(indices).any() and len(a) == proof["rows"] and proof["failed"] == len(errors)
    assert len(a) + len(errors) == (360 if t == "regular" else 240)
    with np.load(folder / "values.npz", allow_pickle=False) as f:
        values = f["net"]
    assert np.isfinite(values).all()
    matches(values.sum(1), a.净收益)
    matches(values.mean(1), a.每小时)
    matches(values.min(1), a.最差小时)
    daily = values.reshape(len(a), -1, 24).sum(2)
    matches(daily.min(1), a.最差日)
    matches(np.sort(daily, axis=1)[:, : math.ceil(daily.shape[1] * 0.05)].mean(1), a.尾部日均值)
    matches(a.每万元持仓每小时, 10000.0 * a.每小时 / a.平均持仓)
    matches(c.groupby(indices).净收益.sum().reindex(a.set_index(indices).index), a.净收益)
    nav = 10000 + np.column_stack((np.zeros(len(a)), values.cumsum(1)))
    assert nav.min() > 0
    matches(a.最低权益, nav.min(1))
    matches(a.最大回撤, 100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1))
    for kind in (t, "direct"):
        q, _, paths, missing, parent = validated(y, o, kind)
        if kind == t:
            assert parent == proof["checks"]
        assert missing.empty
        for i, v in q[q.策略.isin(a.账户.unique()) & (q.费用 == t) & (q.启动 < 6)].iterrows():
            target = a[
                (a.账户 == v.策略) & (a.起点 == v.启动) & (a.延迟 == v.延迟秒) & (a.策略 == 4 * v.复投)
            ]
            assert len(target) == 1
            matches(values[target.index[0]], paths[i])
    return digest(receipt), a, c, daily, errors


def annual(y, o, t):
    key = y, o, t
    receipt, a, c, daily, errors = load(*key)
    results = []
    series = {}
    events = []
    hours = daily.shape[1] * 24
    for uid, samples in a.groupby("账户"):
        first = samples[samples.策略 == 0].sort_values(["起点", "延迟"])
        assert len(first) == (18 if t == "regular" else 12)
        for group in range(10):
            data = samples[samples.策略 == group].sort_values(["起点", "延迟"])
            prefix = [*key, uid, group]
            if len(data) != len(first):
                assert len(errors[(errors.账户 == uid) & (errors.策略 == group)]) + len(data) == len(first)
                continue
            name = data.规则.iloc[0]
            matches(first[["起点", "延迟"]], data[["起点", "延迟"]])
            increase = data.每小时.to_numpy() - first.每小时.to_numpy()
            before = first.平均持仓.to_numpy()
            after = data.平均持仓.to_numpy()
            size = (after - before) * first.每小时.to_numpy() / before
            unit = after * (data.每小时.to_numpy() / after - first.每小时.to_numpy() / before)
            matches(size + unit, increase)
            by_asset = c[(c.账户 == uid) & (c.策略 == group)].groupby("合约").净收益.sum() / len(data)
            matches(by_asset.sum(), data.净收益.mean())
            change = daily[data.index] - daily[first.index]
            matches(change.sum(1) / hours, increase)
            series[uid, group] = change.mean(0)
            loss_ratio = data.尾部日均值.mean() / first.尾部日均值.mean()
            assert loss_ratio > 0
            oldest = data.最久未恢复.max()
            worst = daily[data.index]
            line, day = np.unravel_index(worst.argmin(), worst.shape)
            date = pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=int(day))
            events.append(
                [
                    *prefix,
                    name,
                    date.strftime("%Y-%m-%d"),
                    int(data.iloc[line].起点),
                    int(data.iloc[line].延迟),
                    worst[line, day],
                    daily[first.index[line], day],
                ]
            )
            results.append(
                [
                    *prefix,
                    name,
                    hours,
                    len(data),
                    data.每小时.mean(),
                    increase.mean(),
                    int((increase > 1.0e-8).sum()),
                    data.平均持仓.mean(),
                    data.每万元持仓每小时.mean(),
                    size.mean(),
                    unit.mean(),
                    data.最大回撤.mean(),
                    data.最大回撤.mean() - first.最大回撤.mean(),
                    data.最大回撤.max(),
                    data.尾部日均值.mean(),
                    100 * (loss_ratio - 1.0),
                    data.最差日.min(),
                    data.最差小时.min(),
                    oldest,
                    data.回撤中小时.mean() / hours * 100,
                    data.最高敞口权益比.max(),
                    int(data.敞口超权益小时.sum()),
                    data.最低权益.min(),
                    data.最大持仓.max(),
                    data.交易成本.mean() / hours,
                    data.资金费.mean() / hours,
                    data.调仓额.mean() / hours,
                    by_asset.idxmax(),
                    by_asset.max() / hours,
                ]
            )
    return receipt, results, series, events, errors.values.tolist()


def write_result(name, fields, rows):
    def show(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    out = HOME / (name + ".csv")
    assert all(len(r) == len(fields.split()) for r in rows)
    write(out, fields.split(), [[show(v) for v in row] for row in rows])
    return out.name, digest(out)


def collect():
    assert digest(ROOT / "growth-budget.json") == RULE
    records = {}
    facts = []
    extremes = []
    issues = []
    series = {}
    for y, o in CASES:
        for t in ("regular", "pressure"):
            stamp, items, history, days, failed = annual(y, o, t)
            records[f"{t}-{y}-{o}"] = stamp
            facts.extend(items)
            extremes.extend(days)
            issues.extend(failed)
            for idx, values in history.items():
                series[(y, o, t, *idx)] = values
    prefix = "年 剔除LAB 情景 账户 策略 规则 "
    keys = (
        prefix
        + "小时 路径 每小时 增量 改善条数 平均持仓 每万元持仓每小时 规模项 效率项 平均回撤 回撤变化 最差回撤 尾部日均值 尾部损失增幅 最差日 最差小时 最久未恢复 回撤小时占比 最高敞口权益比 敞口超权益小时 最低权益 最大持仓 每小时交易成本 每小时资金费 每小时调仓额 最大收益币 收益贡献每小时"
    )
    frame = pd.DataFrame(facts, columns=keys.split())
    totals = []
    flags = []
    for uid, account in frame.groupby("账户"):
        valid = sorted(i for i, g in account.groupby("策略") if len(g) == 10)
        assert valid[0] == 0
        for t in ("regular", "pressure"):
            for omit in (0, 1):
                blocks = [
                    np.stack([series[y, omit if y == 2026 else 0, t, uid, i] for i in valid])
                    for y in (2023, 2024, 2025, 2026)
                ]
                estimates = bootstrap(blocks, 28)
                for group, (mean, lower, upper, corrected) in zip(valid, estimates, strict=True):
                    data = account[
                        (account.策略 == group)
                        & (account.情景 == t)
                        & ((account.年 < 2026) | (account.剔除LAB == omit))
                    ]
                    weeks = data.小时.sum()
                    assert len(data) == 4

                    def rate(k):
                        return (data.小时 * data[k]).sum() / weeks

                    matches(rate("增量"), mean)
                    totals.append(
                        [
                            uid,
                            group,
                            data.规则.iloc[0],
                            t,
                            omit,
                            weeks,
                            rate("每小时"),
                            mean,
                            int((data.增量 > 1.0e-8).sum()),
                            rate("平均持仓"),
                            rate("每万元持仓每小时"),
                            rate("规模项"),
                            rate("效率项"),
                            data.平均回撤.mean(),
                            data.回撤变化.max(),
                            data.最差回撤.max(),
                            data.尾部日均值.mean(),
                            data.尾部损失增幅.max(),
                            data.最差日.min(),
                            data.最差小时.min(),
                            data.最久未恢复.max(),
                            data.最高敞口权益比.max(),
                            data.最低权益.min(),
                            data.最大持仓.max(),
                            rate("每小时交易成本"),
                            rate("每小时资金费"),
                            lower,
                            upper,
                            corrected,
                        ]
                    )
        for group in valid[1:]:
            base = [r for r in totals if r[0] == uid and r[1] == group and r[4] == 0]
            all_groups = account[account.策略 == group]
            gain = min(r[7] for r in base)
            wins = min(r[8] for r in base)
            alternate = all_groups[all_groups.剔除LAB == 1].增量.min()
            draw = all_groups.回撤变化.max()
            loss = all_groups.尾部损失增幅.max()
            issues_found = []
            if gain <= 0:
                issues_found.append("总体增量")
            if wins < 3:
                issues_found.append("改善年数")
            if alternate <= 0:
                issues_found.append("递补增量")
            if draw > 1.0:
                issues_found.append("年度平均回撤")
            if loss > 10.0:
                issues_found.append("尾部日损失")
            flags.append(
                [
                    uid,
                    group,
                    all_groups.规则.iloc[0],
                    gain,
                    wins,
                    alternate,
                    draw,
                    loss,
                    int(not issues_found),
                    "、".join(issues_found),
                ]
            )
    head = "账户 策略 规则 情景 剔除LAB 小时 每小时 增量 改善年 平均持仓 每万元持仓每小时 规模项 效率项 平均回撤 最大回撤增幅 最差回撤 尾部日均值 尾部损失增幅 最差日 最差小时 最久未恢复 最高敞口权益比 最低权益 最大持仓 每小时交易成本 每小时资金费 二十八日下限 二十八日上限 多重比较下限"
    files = dict(
        [
            write_result("annual", keys, facts),
            write_result("summary", head, totals),
            write_result(
                "decisions",
                "账户 策略 规则 最低增量 改善年数 递补最低增量 回撤最大增幅 尾部最大增幅 通过 未通过原因",
                flags,
            ),
            write_result("worst", prefix + "日期 起点 延迟 当日 原规则当日", extremes),
            write_result("failures", "年 剔除LAB 情景 账户 起点 延迟 策略 规则 原因", issues),
        ]
    )
    frozen(
        HOME / "conclusion.json",
        dict(method=RULE, code=digest(Path(__file__)), files=files, sources=records, failed=len(issues)),
    )
    print(len(facts), len(totals), len(flags), len(issues))
    print([(r[0], r[2], round(r[3], 5)) for r in flags if r[-2]])


if __name__ == "__main__":
    collect()
