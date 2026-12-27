from pathlib import Path
import numpy as np
import pandas as pd
import math
from family_review import SOURCE, ROOT, CASES, validated, matches
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.basket import utc

RULE = "d0f753d36c7fb863a4b76e8a8863d626310d1a67cd433636267babe35a7c7616"
STORE = ROOT / "loss-sources"


def load(y, o):
    folder = STORE / f"{y}-{o}"
    info = read(folder / "proof.json")
    assert (
        info["plan"] == RULE
        and info["program"] == digest(SOURCE / "full_credits.py")
        and info["engine"] == digest(SOURCE / "loss_engine.py")
    )
    assert all(digest(folder / name) == v for name, v in info["files"].items())
    route = ROOT / "strategy-routing" / f"{y}-{o}.json"
    assert info["inputs"] == digest(route) and digest(route.with_suffix(".npz")) == read(route)["sha"]
    assert info["score"] == digest(ROOT / "score-inputs" / f"{y}-{o}.json")
    with np.load(route.with_suffix(".npz"), allow_pickle=False) as features:
        inputs = pd.DataFrame(features["inputs"], columns=read(route)["columns"])
        times = features["clock"]
    ledger = pd.read_csv(folder / "ledger.csv")
    cuts = pd.read_csv(folder / "losses.csv")
    details = pd.read_csv(folder / "contract.csv")
    keys = ["账户", "起点", "延迟"]
    assert cuts[keys].equals(ledger[keys]) and not cuts.duplicated(keys).any()
    assert len(cuts) == len(ledger) == 72
    matches(details.groupby(keys).净收益.sum().reindex(cuts.set_index(keys).index), cuts.净收益)
    with np.load(folder / "hourly.npz", allow_pickle=False) as f:
        matrix = f["data"]
        assert np.array_equal(times, f["clock"])
    assert np.isfinite(matrix).all() and matrix.shape == (len(ledger), len(times), len(info["columns"]))
    matches(matrix[:, :, :6].sum(2), matrix[:, :, 6])
    matches(matrix[:, :, 6].sum(1), ledger.净收益)
    matches(cuts.高点净值 - cuts.低点净值, -cuts.净收益)
    for kind in ("regular", "direct"):
        r, _, paths, failed, sha = validated(y, o, kind)
        assert failed.empty
        for i, v in r[
            (r.策略.isin(ledger.账户)) & (r.复投 == 0) & (r.启动 < 6) & (r.费用 == "regular")
        ].iterrows():
            idx = ledger[(ledger.账户 == v.策略) & (ledger.起点 == v.启动) & (ledger.延迟 == v.延迟秒)]
            assert len(idx) == 1 and idx.iloc[0].参照 == sha
            matches(paths[i], matrix[idx.index[0], :, 6])
    for i, r in cuts.iterrows():
        components = matrix[i, :, :7]
        nav = 10000 + np.r_[0.0, components[:, 6].cumsum()]
        dd = 100 * (1 - nav / np.maximum.accumulate(nav))
        low = int(np.argmax(dd))
        high = int(np.argmax(nav[: low + 1]))
        matches(r.回撤百分比, dd[low])
        assert utc(int(times[0] + low * 3600)) == r.低点UTC and utc(int(times[0] + high * 3600)) == r.高点UTC
        matches(components[high:low].sum(0), r[info["columns"][:7]].to_numpy(dtype=float))
    return ledger, cuts, matrix, times, inputs, digest(folder / "proof.json")


def windows(q, returns, hours):
    totals = returns[q].sum(0)
    count = int(q.sum())
    if not count:
        return None
    return [count, *totals.tolist(), *(totals / count).tolist(), totals[-1] / hours]


def scenes(x):
    level = x.mean24
    trend = x.mean168
    broad = x.breadth24
    directions = np.select(
        [(level > 0) & (trend > 0), (level > 0) & (trend <= 0), (level <= 0) & (trend > 0)],
        ["七日和一日均上涨", "周跌日涨", "周涨日跌"],
        default="七日和一日均下跌",
    )
    depth = np.select([broad >= 0.8, broad <= 0.2], ["八成以上上涨", "上涨至多两成"], default="涨跌分化")
    pressure = np.select(
        [x.active6 > 0.05, x.active6 < -0.05], ["主动买入占优", "主动卖出占优"], default="主动量差较小"
    )
    crowd = np.select(
        [x.interest24 > 0, x.interest24 <= 0], ["持仓量增长", "持仓量下降或不变"], default="未观测"
    )
    return [
        ("趋势", directions),
        ("宽度", depth),
        ("主动成交", pressure),
        ("持仓", crowd),
        ("趋势和主动成交", np.char.add(np.char.add(directions, "/"), pressure)),
    ]


def save(filename, title, records):
    file = STORE / (filename + ".csv")

    def cast(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 7) or 0.0
        return v

    keys = title.split()
    assert all(len(row) == len(keys) for row in records)
    write(file, keys, [[cast(v) for v in row] for row in records])
    return file.name, digest(file)


def analyze(y, o):
    base, drawn, x, times, measures, sign = load(y, o)
    spans = []
    summary = []
    groups = []
    earnings = []
    hours = len(times)
    matrix = scenes(measures)
    period = pd.to_datetime(times, unit="s", utc=True)
    for uid, batch in base.groupby("账户", sort=True):
        subset = x[batch.index]
        combined = subset.mean(0)
        observed = combined[:, :7]
        daily = observed[:, 6].reshape(-1, 24).sum(1)
        n = math.ceil(len(daily) * 0.05)
        bad = np.isin(np.arange(hours) // 24, np.argsort(daily)[:n])
        favorable = observed[:, 6] > 0
        loss = observed[:, 6] < 0
        for title, mask in [
            ("全期", np.ones(hours, bool)),
            ("净亏损小时", loss),
            ("净盈利小时", favorable),
            ("最弱百分之五日期", bad),
        ]:
            row = windows(mask, observed, hours)
            if row:
                spans.append([y, o, uid, title, *row])
        p = drawn[drawn.账户 == uid]
        names = ["市场方向", "选币", "仓位分配", "交易成本影响", "资金费影响", "预计退出成本影响", "净收益"]
        totals = p[names].mean()
        declines = p[names[:-1]].idxmin(axis=1).value_counts()
        weakest = p.首要合约.value_counts()
        summary.append(
            [
                y,
                o,
                uid,
                len(p),
                p.回撤百分比.mean(),
                p.回撤百分比.max(),
                p.持续小时.median(),
                p.恢复UTC.isna().sum(),
                *totals.tolist(),
                declines.index[0],
                declines.iloc[0],
                weakest.index[0],
                weakest.iloc[0],
            ]
        )
        metrics = []
        for phase, g in batch.groupby("起点", sort=True):
            block = x[g.index]
            assert len(block) == 3 and np.all(block[:, :, 12] == block[:1, :, 12])
            assert np.max(abs(block[:, :, 11] - block[:1, :, 11])) < 1.0e-9
            idx = np.flatnonzero(block[0, :, 12] > 0.0)
            cols = idx[:, None] + np.arange(6)
            ok = (cols[:, -1] < hours) & (
                period.month[idx] == period.month[np.minimum(hours - 1, cols[:, -1])]
            )
            idx = idx[ok]
            cols = cols[ok]
            assert len(idx) and (times[idx] // 3600 % 6 == phase).all()
            portfolio = block[:, :, 0:7].mean(0)[cols].sum(1)
            metrics.extend(
                [
                    [int(i), float(code), *values.tolist()]
                    for i, code, values in zip(idx, block[0, idx, 11], portfolio, strict=True)
                ]
            )
        metrics = np.array(sorted(metrics, key=lambda row: row[0]))
        stamps = metrics[:, 0].astype(int)
        assert len(stamps) == len(np.unique(stamps))
        net = metrics[:, 1]
        portfolio = metrics[:, 2:]
        sides = np.select([net < -0.10, net > 0.10], ["净空头", "净多头"], default="方向接近中性")
        for feature, labels in matrix:
            labels = labels[stamps]
            for side in ("全体", "净空头", "净多头", "方向接近中性"):
                eligible = np.ones(len(stamps), bool) if side == "全体" else sides == side
                for regime in sorted(set(labels[eligible])):
                    active = eligible & (labels == regime)
                    entry = portfolio[active]
                    moments = stamps[active]
                    groups.append(
                        [
                            y,
                            o,
                            uid,
                            feature,
                            side,
                            regime,
                            len(entry),
                            len(set(moments // 24)),
                            net[active].mean(),
                            (entry[:, 6] > 0).mean(),
                            *entry.mean(0).tolist(),
                            np.median(entry[:, 6]),
                            np.quantile(entry[:, 6], 0.05),
                            np.quantile(entry[:, 6], 0.95),
                        ]
                    )
        for m in np.arange(1, 13):
            valid = period.month == m
            earnings.append([y, o, uid, m, int(np.sum(valid)), *observed[valid].sum(0).tolist()])
    return spans, summary, groups, earnings, sign


def main():
    assert digest(ROOT / "loss-sources.json") == RULE
    spans = []
    summaries = []
    groups = []
    earnings = []
    prior = {}
    for y, o in CASES:
        a, b, c, d, stamp = analyze(y, o)
        spans.extend(a)
        summaries.extend(b)
        groups.extend(c)
        earnings.extend(d)
        prior[f"{y}-{o}"] = stamp
    names = "方向 选币 仓位 交易成本 资金费 平仓准备 净收益"
    rates = " ".join("分时" + s for s in names.split())
    key = "年 剔除LAB 账户 "
    files = dict(
        [
            save("intervals", key + "区间 小时 " + names + " " + rates + " 按全年小时分摊", spans),
            save(
                "declines",
                key
                + "路径 平均回撤 最差回撤 回撤时长中位数 未恢复条数 "
                + names
                + " 常见主因 条数 最频繁合约 次数",
                summaries,
            ),
            save(
                "situations",
                key
                + "场景规则 方向分组 市场状态 六小时事件 决策天数 平均目标净方向 盈利率 "
                + names
                + " 中位数 低分位 高分位",
                groups,
            ),
            save("monthly", key + "月 小时 " + names, earnings),
        ]
    )
    frozen(STORE / "result.json", dict(plan=RULE, study=digest(Path(__file__)), files=files, records=prior))
    print(len(spans), len(summaries), len(groups), len(earnings))
    print([(r[0], r[1], r[15], r[16]) for r in summaries if r[2] == "regime-half"])


if __name__ == "__main__":
    main()
