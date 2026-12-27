from pathlib import Path
import numpy as np
import pandas as pd
from family_review import ROOT, SOURCE, CASES, validated, matches
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write

HOME = ROOT / "weak-long-history"
RULE = "34161d2751805213a0e69919e6652eef392d8af91c54ef08a8968f40e9a883e0"
SIDES = ("全部条件", "略去持仓量", "略去主动买卖", "略去排名")
META = ["年", "剔除LAB", "起点", "决策时间", "目标", "多头对照", "条件", "小时"]


def batch(year, omit):
    a, _, _, missing, proof = validated(year, omit, "slow")
    assert not len(missing)
    anchor = a[a.费用 == "regular"].set_index(["启动", "延迟秒"])
    refs = {}
    rows = []
    skips = []
    events = []
    for phase in (0, 1):
        f = HOME / f"{year}-{omit}-{phase}"
        signed = read(f / "summary.json")
        assert signed["plan"] == RULE and signed["inputs"] == proof
        replacement = (year, omit, phase) == (2026, 1, 1)
        program = "weak_overlap.py" if replacement else "weak_history.py"
        if replacement:
            assert (
                digest(ROOT / "weak-history-overlap.json")
                == signed["correction"]
                == "d46205a866f882b2f01639af2d57877a578d265ba9cd6b8fb171a735f1fb6a3d"
            )
        assert signed["script"] == digest(SOURCE / program) and signed["engine"] == digest(
            SOURCE / "conditional_trim.py"
        )
        assert all(digest(f / k) == v for k, v in signed["files"].items())
        refs[f.name] = digest(f / "summary.json")
        logs = signed["counts"]
        rows.append(
            [year, omit, phase, *[logs.get(k, 0) for k in ["批次", "末端", "资料缺失", "可检验", *SIDES]]]
        )
        assert rows[-1][3] == sum(rows[-1][4:7])
        controls = pd.read_csv(f / "baseline.csv")
        assert len(controls) == 72 and not controls.duplicated(["起点", "延迟"]).any()
        index = pd.MultiIndex.from_frame(controls[["起点", "延迟"]])
        source = anchor.loc[index]
        matches(source.净收益, controls.净收益)
        matches(source.成交笔数, controls.成交数)
        missing = pd.read_csv(f / "gaps.csv")
        skips.extend(
            [year, omit, phase, mode, r, count]
            for (mode, r), count in missing.groupby(["条件", "原因"]).size().items()
        )
        data = pd.read_csv(f / "cases.csv")
        assert not data.duplicated(META + ["动作", "延迟"]).any()
        assert (data.起点 % 2 == phase).all() and (data.目标 != data.多头对照).all()
        assert (data["实际减仓金额"] >= -0.0001).all()
        matches(data.净收益 - data.原方案净收益, data.增量)
        matches(data.交易前差异 - data.费用差 - data.资金费差 - data.预留成本差, data.增量)
        assert (data[data.条件 != 3].排名 <= 4).all() and (data[data.条件 != 2].主动量差 < 0).all()
        assert (data[data.条件 != 1].持仓增幅 > 0).all()
        cols = META + ["延迟"]
        main = data[data.动作 == 1].set_index(cols).sort_index()
        for act, name in ((0, "不动"), (2, "减另一只"), (3, "分散"), (4, "全退")):
            alt = data[data.动作 == act].set_index(cols).sort_index()
            assert main.index.equals(alt.index)
            matches(main.相对价格, alt.相对价格)
            main[name] = main.净收益 - alt.净收益
            if act == 2:
                main["金额差幅度"] = abs(main.实际减仓金额 - alt.实际减仓金额) / np.maximum(
                    1.0, main.实际减仓金额
                )
        matches(main.不动, main.增量)
        result = main.reset_index().groupby(META, as_index=False, sort=True)
        unit = result[
            [
                "相对价格",
                "首小时目标损益",
                "新仓",
                "目标敞口",
                "对照敞口",
                "实际减仓金额",
                "金额差幅度",
                "不动",
                "减另一只",
                "分散",
                "全退",
                "费用差",
                "资金费差",
                "预留成本差",
                "交易前差异",
            ]
        ].mean()
        unit["延迟数"] = result.size()["size"].values
        assert (unit.延迟数 <= 3).all()
        events.append(unit)
    return refs, rows, skips, pd.concat(events, ignore_index=True)


def intervals(values, generator):
    dates = pd.to_datetime(values.决策时间, utc=True).dt.floor("D")
    q = values[["不动", "减另一只", "分散", "相对价格"]].copy()
    q["n"] = 1.0
    grouped = q.groupby(dates).sum().sort_index()
    if len(grouped) < 4:
        return [None] * 8
    index = pd.date_range(grouped.index[0], grouped.index[-1], freq="D")
    samples = grouped.reindex(index, fill_value=0.0).values
    width = 7
    size = len(samples)
    picks = generator.integers(0, size, (2000, (size + width - 1) // width))
    plan = (picks[:, :, None] + np.arange(width)) % size
    stream = plan.reshape(len(picks), -1)[:, :size]
    totals = np.column_stack([samples[stream, j].sum(1) for j in range(samples.shape[1])])
    used = totals[totals[:, -1] > 0]
    returns = used[:, :-1] / used[:, -1:]
    return np.quantile(returns, [0.025, 0.975], axis=0).T.ravel().tolist()


def reduce(events, random):
    rows = []
    uncertainty = []
    for key, d in events.groupby(["年", "剔除LAB", "条件", "小时"], sort=True):
        primary = key[-2] == 0 and key[-1] == 6
        for split, k in [
            ("全体", d),
            ("首小时亏损", d[d.首小时目标损益 < 0]),
            ("首小时非负", d[d.首小时目标损益 >= 0]),
            ("金额差不超过一成", d[d.金额差幅度 <= 0.10]),
            ("延迟齐全", d[d.延迟数 == 3]),
            ("首次买入", d[d.新仓 == 1.0]),
        ]:
            if not len(k) or (split != "全体" and not primary):
                continue
            days = k.决策时间.str[:10].nunique()
            metrics = [
                k.相对价格.mean(),
                (k.相对价格 < 0.0).mean(),
                k.不动.mean(),
                k.减另一只.mean(),
                k.分散.mean(),
                k.全退.mean(),
                k.不动.median(),
                (k.不动 > 0).mean(),
                k.实际减仓金额.mean(),
                k.费用差.mean(),
                k.资金费差.mean(),
                k.预留成本差.mean(),
                k.交易前差异.mean(),
            ]
            rows.append([*key, split, len(k), days, k.目标.nunique(), int((k.延迟数 < 3).sum()), *metrics])
            if primary and split == "全体":
                uncertainty.append([*key, split, len(k), days, *intervals(k, random)])
    return rows, uncertainty


def save(name, header, rows):
    target = HOME / (name + ".csv")

    def clean(v):
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    assert all(len(r) == len(header.split()) for r in rows)
    write(target, header.split(), [[clean(v) for v in r] for r in rows])
    return target.name, digest(target)


def calculate():
    assert digest(ROOT / "weak-long-history.json") == RULE
    sources = {}
    all_rows = []
    filters = []
    missed = []
    for year, omit in CASES:
        signed, count, gaps, table = batch(year, omit)
        sources.update(signed)
        all_rows.append(table)
        filters.extend(count)
        missed.extend(gaps)
    every = pd.concat(all_rows, ignore_index=True)
    assert not every.duplicated(META).any()
    combined = every[(every.剔除LAB == 0)].copy()
    combined["年"] = 0
    sample = pd.concat([every, combined], ignore_index=True)
    summaries, counts = reduce(sample, np.random.default_rng(706099))
    details = every[every.条件 == 0]
    fields = "年 剔除LAB 条件 小时 分组 事件数 决策日 合约数 延迟不全 相对价格 目标较弱比例 比不动 比减另一只 比分散 比退出 比不动中位数 胜不动 实际减仓额 费用变化 资金费变化 预留成本变化 交易前变化"
    frame = pd.DataFrame(summaries, columns=fields.split())
    principal = frame[(frame.条件 == 0) & (frame.小时 == 6) & (frame.分组 == "全体")]
    assert len(principal) == 6
    requirements = []
    for field in ["比不动", "比减另一只", "比分散"]:
        matched = principal[principal.剔除LAB == 0]
        result = matched[matched.年 == 0][field].iloc[0]
        good = (matched[matched.年 > 0][field] > 0).sum()
        replace = principal[principal.剔除LAB == 1][field].iloc[0]
        requirements.append(
            [field, result, int(good), replace, int(result > 0 and good >= 3 and replace > 0)]
        )
    files = dict(
        [
            save(
                "counts",
                "年 剔除LAB 半组 批次 末端 缺失 有效 全部 不要求持仓量 不要求主动买卖 不要求排名",
                filters,
            ),
            save("omitted", "年 剔除LAB 半组 条件 原因 次数", missed),
            save("results", fields, summaries),
            save("check", "比较 四年增量 改善年数 递补增量 通过", requirements),
            save(
                "bands",
                "年 剔除LAB 条件 小时 分组 样本 决策日 不动下限 不动上限 另一只下限 另一只上限 分散下限 分散上限 价格下限 价格上限",
                counts,
            ),
            save("focus", " ".join(details.columns), details.values.tolist()),
        ]
    )
    frozen(
        HOME / "conclusion.json",
        dict(
            plan=RULE,
            source=digest(Path(__file__)),
            files=files,
            inputs=sources,
            passed=bool(all(v[-1] for v in requirements)),
        ),
    )
    print(len(every), len(details), len(summaries), len(missed))
    print([(r[0], round(r[1], 5), r[2], round(r[3], 5), r[4]) for r in requirements])


if __name__ == "__main__":
    calculate()
