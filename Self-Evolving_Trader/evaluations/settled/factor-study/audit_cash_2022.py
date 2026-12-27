from __future__ import annotations
from pathlib import Path
import math
import pandas as pd
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.live_table import write

SOURCE = Path("evaluations/settled/factor-study")
FOLDER = SOURCE / "iteration/minute-fills"
HOME = FOLDER / "stress-2022"
RESULT = HOME / "paths"
POLICY = "d3c2d99c9403d9cf6134f01c464f0446128ce358d9b69db72e3ba3d62cd6aac2"
EXPIRY = "0669d70eeb3e9e2994ad140642cde74ba7893fa024089d45bb3e66494f03aaa4"
COLUMNS = "情景 启动 延迟 方案".split()
IDS = (
    "base-relative",
    "regime-half",
    "relative-ratio-buffer",
    "ridge-short",
    "ridge-with-buffer-long",
    "selected-long-equal-short",
    "equal-short",
    "equal-long",
)


def matches(a, b):
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-6)


def records(name):
    return pd.read_csv(RESULT / (name + ".csv"))


def check():
    proof = read(RESULT / "manifest.json")
    assert proof["plan"] == POLICY == digest(FOLDER / "stress-2022.json")
    assert proof["expiry"] == EXPIRY == digest(HOME / "settlement/valuation-plan.json")
    assert proof["source"] == digest(SOURCE / "cash_replay_2022.py") and proof["minute"] == digest(
        SOURCE / "minute_cash_2022.py"
    )
    assert all(digest(RESULT / name) == v for name, v in proof["files"].items())
    folder = HOME / "strategy-inputs"
    assert proof["inputs"] == digest(folder / "registry.json")
    data = read(folder / "registry.json")
    assert data["source"] == digest(SOURCE / "plan_2022.py") and data["positions"] == digest(
        HOME / "position-evidence.json"
    )
    assert data["prices"] == digest(HOME / "normalized.json")
    assert all(digest(folder / k) == v for k, v in data["files"].items() if k.endswith(".csv"))
    assert data["model"] == read(HOME / "corrected-match.json")["remote"]
    a = records("annual")
    m = records("months")
    f = records("failures")
    c = records("assets")
    exits = records("expiry")
    variation = records("uncertainty")
    blocked = records("shortfalls")
    with np.load(RESULT / "hourly.npz", allow_pickle=False) as fz:
        path = fz["net"]
    assert len(a) == proof["curves"] and len(f) == proof["missing"] and path.shape == (len(a), 8760)
    assert not a.duplicated(COLUMNS).any() and not m.duplicated(COLUMNS + ["月份"]).any()
    assert len(m) == 12 * len(a) and (a.小时 == 8760).all() and np.isfinite(path).all()
    assert a.分钟复算误差.max() < 1.0e-5 and (a.最低小时净值 > 0).all()
    matches(path.sum(1), a.净收益)
    matches(path.mean(1), a.每小时)
    matches(path.min(1), a.最差小时)
    matches(path.reshape(len(a), 365, 24).sum(2).min(1), a.最差日)
    nav = np.c_[np.zeros(len(a)), path.cumsum(1)] + 10000.0
    matches((1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1) * 100, a.最大回撤)
    matches(nav.min(1), a.最低小时净值)
    matches(
        a[["方向贡献", "选币贡献", "仓位贡献", "交易成本影响", "资金费影响", "平仓准备影响"]].sum(1), a.每小时
    )
    matches((a.交易成本影响 + a.平仓准备影响) * (-8760), a.交易成本)
    matches(a.资金费影响 * (-8760), a.资金费净支出)
    ordered = a.set_index(COLUMNS).index
    matches(c.groupby(COLUMNS).净收益.sum().reindex(ordered), a.净收益)
    m["经历分钟"] = (pd.to_datetime(m.月份 + "-01").dt.days_in_month) * 1440
    for column, total in [
        ("当月收益", "净收益"),
        ("交易成本", "交易成本"),
        ("交易数", "成交数"),
        ("调仓时点数", "有效调仓时点"),
        ("缺少调仓数据", "缺少调仓数据"),
    ]:
        matches(m.groupby(COLUMNS)[column].sum().reindex(ordered), a[total])
    group = m.groupby(COLUMNS)
    matches(group.最低压力权益.min().reindex(ordered), a.最低分钟压力权益)
    matches(group.最大持仓权益比.max().reindex(ordered), a.最高持仓权益比)
    matches(group.权益不足时点.count().reindex(ordered), a.权益不利时点数)
    assert int(a.部分成交.sum() + a.未成交.sum()) == len(blocked)
    assert len(exits) == a.合约终止次数.sum()
    if len(exits):
        assert set(exits.终止时间) == {"2022-05-12T15:30:00Z"} and set(exits.合约) == {"LUNAUSDT"}
        matches(exits.groupby(COLUMNS).原持仓.sum().reindex(ordered, fill_value=0), a.终止持仓量)
    method = read(HOME / "settlement/valuation-plan.json")["method"]
    levels = method["prices"]
    assert set(a.结算价) == {levels[0]}
    assert not variation.duplicated(COLUMNS + ["结算价"]).any()
    restricted = variation.merge(
        a[COLUMNS + ["净收益", "最大回撤", "合约终止次数"]],
        on=COLUMNS,
        how="left",
        suffixes=("", "基准"),
        validate="many_to_one",
    )
    assert not restricted.净收益基准.isna().any()
    matches(restricted.净收益 - restricted.净收益基准, restricted.收益差)
    matches(restricted.回撤 - restricted.最大回撤, restricted.回撤差)
    assert (restricted.loc[restricted.合约终止次数 == 0, "收益差"].abs() < 1.0e-7).all()
    assert len(variation) + len(f[f.结算价 != levels[0]]) == len(a) * len(levels)
    assert len(a) + len(f[f.结算价 == levels[0]]) == 900
    matches(variation[variation.结算价 == levels[0]].set_index(COLUMNS).净收益.reindex(ordered), a.净收益)
    calendar = pd.date_range("2022-01-01", periods=8760, freq="h")
    for month in range(1, 13):
        dates = calendar.month == month
        part = m[m.月份 == f"2022-{month:02}"].set_index(COLUMNS)
        matches(part.当月收益.reindex(ordered), path[:, dates].sum(1))
    return a, m, f, c, path, variation


def table(name, fields, rows):
    cols = fields.split()
    file = RESULT / f"{name}.csv"

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            return round(float(v), 8) or 0.0
        if isinstance(v, np.integer):
            return int(v)
        return v

    payload = [[clean(v) for v in r] for r in rows]
    assert all(len(r) == len(cols) for r in payload), (name, len(cols), len(payload[0]))
    write(file, cols, payload)
    return file.name, digest(file)


def analyze():
    a, m, missing, assets, pnl, prices = check()
    summary = []
    timings = []
    outcomes = []
    combined = []
    sensitivity = []
    comparisons = []
    sources = {}
    idset = set(IDS)
    assert set(a.方案) <= idset
    for tier, expected in (("regular", 18), ("pressure", 12)):
        rows = a[a.情景 == tier]
        early = rows[rows.启动 < 6]
        errors = missing[missing.情景 == tier]
        phase = 0
        for name in IDS:
            active = early[early.方案 == name]
            failures = errors[(errors.方案 == name) & (errors.启动 < 6)]
            if len(active) != expected:
                outcomes.append([tier, name, len(active), len(failures), None, None, "路径存在缺口"])
                continue
            keys = active.index
            hours = pnl[keys]
            times = np.r_[0, np.cumsum([744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744])]
            assert times[-1] == 8760
            monthly = [
                hours[:, start:end].sum(1).mean() for start, end in zip(times[:-1], times[1:], strict=True)
            ]
            assert abs(math.fsum(monthly) - active.净收益.mean()) < 1.0e-6
            raw = (
                assets[(assets.情景 == tier) & (assets.方案 == name) & (assets.启动 < 6)]
                .groupby("合约")
                .净收益.sum()
                / expected
            )
            assert abs(raw.sum() - active.净收益.mean()) < 1.0e-6
            worst = int(active.最大回撤.idxmax())
            low = int(active.最低分钟压力权益.idxmin())
            win = int((active.净收益 > 0).sum())
            rate = active.每小时.mean()
            risk = int((active.权益不利时点数 > 0).sum())
            summary.append(
                [
                    tier,
                    name,
                    len(active),
                    rate,
                    active.每小时.min(),
                    active.每小时.max(),
                    win,
                    sum(v > 0 for v in monthly),
                    active.最大回撤.mean(),
                    active.最大回撤.max(),
                    active.最差日.min(),
                    active.最差小时.min(),
                    active.最低小时净值.min(),
                    active.最低分钟压力权益.min(),
                    active.最高持仓权益比.max(),
                    active.平均持仓.mean(),
                    active.交易成本.mean() / 8760,
                    active.资金费净支出.mean() / 8760,
                    int(active.合约终止次数.sum()),
                    int(active.未成交.sum()),
                    int(active.部分成交.sum()),
                    int(active.缺少调仓数据.sum()),
                    risk,
                    a.最低权益时点[low],
                    a.启动[worst],
                    a.延迟[worst],
                    raw.idxmax(),
                    raw.max(),
                    rate - raw.max() / 8760,
                    raw.idxmin(),
                    raw.min(),
                    raw.get("LUNAUSDT", 0.0),
                ]
            )
            outcomes.append(
                [
                    tier,
                    name,
                    len(active),
                    len(failures),
                    rate,
                    risk,
                    "完成" if not len(failures) and not risk else "存在压力风险或缺失",
                ]
            )
            for month, gain in enumerate(monthly, 1):
                timings.append([tier, name, month, gain, gain / (times[month] - times[month - 1])])
            choices = prices[(prices.情景 == tier) & (prices.启动 < 6) & (prices.方案 == name)]
            for px, d in choices.groupby("结算价"):
                sensitivity.append(
                    [
                        tier,
                        name,
                        px,
                        len(d),
                        int((d.状态 == "持有").sum()),
                        d.净收益.mean() / 8760,
                        d.回撤.max(),
                        d.收益差.mean(),
                        d.收益差.min(),
                        d.收益差.max(),
                    ]
                )
        for phase in range(12):
            candidates = rows[(rows.启动 // 6 == phase) & rows.方案.isin(IDS[:2])]
            if len(candidates) != 2 * expected:
                continue
            records = []
            for name in IDS[:2]:
                r = candidates[candidates.方案 == name].sort_values(["启动", "延迟"])
                records.append(r)
            first, second = records
            assert np.array_equal(first[["启动", "延迟"]].values, second[["启动", "延迟"]].values)
            gain = second.每小时.to_numpy() - first.每小时.to_numpy()
            draw = second.最大回撤.to_numpy() - first.最大回撤.to_numpy()
            combined.append(
                [
                    tier,
                    phase * 6,
                    len(gain),
                    first.每小时.mean(),
                    second.每小时.mean(),
                    gain.mean(),
                    gain.min(),
                    gain.max(),
                    int((gain > 1e-8).sum()),
                    draw.mean(),
                    draw.max(),
                    int(candidates.权益不利时点数.sum()),
                ]
            )
            if phase != 0:
                continue
            delta = pnl[second.index] - pnl[first.index]
            kept = (np.minimum(pnl[second.index], 0.0) - np.minimum(pnl[first.index], 0.0)).mean()
            opportunity = (np.maximum(pnl[first.index], 0.0) - np.maximum(pnl[second.index], 0.0)).mean()
            assert abs(kept - opportunity - gain.mean()) < 1.0e-7
            comparisons.append(
                [
                    tier,
                    gain.mean(),
                    draw.mean(),
                    kept,
                    opportunity,
                    delta.mean(0).min(),
                    delta.mean(0).max(),
                    (delta.sum(1) > 0).sum(),
                    int((draw > 1.0).sum()),
                    int(gain.mean() > 0 and not candidates.权益不利时点数.any()),
                ]
            )
    for name, header, rows in [
        (
            "sample",
            "情景 方案 路径 每小时 最低启动 最高启动 盈利路径 盈利月 平均回撤 最差回撤 最差日 最差小时 最低小时净值 最低分钟压力权益 最高持仓权益比 平均持仓 每小时交易成本 每小时资金费支出 合约终止次数 未成交 部分成交 缺少调仓数据 触及压力限制路径 最低时点 最高回撤起点 最高回撤延迟 首位合约 收益 去首位每小时 最低合约 合约损益 终止合约贡献",
            summary,
        ),
        ("completeness", "情景 方案 完成路径 缺失 每小时 压力限制 结果", outcomes),
        ("monthly", "情景 方案 月 净收益 每小时", timings),
        ("terms", "情景 方案 假设价格 路径 持有 平均每小时 最大回撤 平均差 最小差 最大差", sensitivity),
        (
            "slots",
            "情景 锚点推迟小时 路径 基准每小时 候选每小时 增量 最差增量 最高增量 优于基准路径 平均回撤增加 最大回撤增加 压力缺口",
            combined,
        ),
        (
            "comparison",
            "情景 增量 平均回撤增量 减少亏损 错失盈利 最差小时差 最佳小时差 改善路径 回撤超一百分点路径 效果为正无压力缺口",
            comparisons,
        ),
    ]:
        key, value = table(name, header, rows)
        sources[key] = value
    complete = len(summary) == 16 and len(comparisons) == 2 and not len(missing)
    verdict = bool(complete and all(r[-1] for r in comparisons))
    frozen(
        RESULT / "review.json",
        dict(
            source=digest(RESULT / "manifest.json"),
            code=digest(Path(__file__)),
            verified=len(a),
            complete=complete,
            passed=verdict,
            outputs=sources,
        ),
    )
    print(len(a), len(m), len(missing), len(prices), complete, verdict, comparisons)
    print([[s[0], s[1], round(s[3], 4), round(s[9], 2)] for s in summary if s[1] in IDS[:4]])


if __name__ == "__main__":
    analyze()
