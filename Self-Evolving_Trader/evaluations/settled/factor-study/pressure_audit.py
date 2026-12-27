from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sim.rate_audit import write_csv
from sim.group_ledger import frozen, read
from sim.regime_observation import digest

ROOT = Path("evaluations/settled/factor-study")
HOME = ROOT / "iteration/minute-fills/pressure-gain"
CASES = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))
LENGTH = {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}
ORDERS = [(x, y) for x in range(6) for y in (180, 600)]


def tab(path):
    return pd.read_csv(path, float_precision="round_trip", encoding="utf-8-sig")


def validate(tag, script):
    plan = HOME / f"{tag}.json"
    meta = read(plan)
    folder = HOME / tag
    proof = read(folder / "receipts.json")
    choices = meta["design"]["方案"]
    assert digest(plan) == proof["plan"] and digest(ROOT / script) == proof["script"]
    assert all(digest(Path(k)) == v for k, v in meta["inputs"].items())
    assert proof["valid"] + proof["failed"] == len(CASES) * 6 * 4 * len(choices)
    net = {}
    accounts = []
    errors = []
    money = []
    checks = []
    for y, o in CASES:
        for phase in range(6):
            name = f"{y}-{o}-{phase}"
            directory = folder / name
            receipt = directory / "verified.json"
            stamp = read(receipt)
            assert digest(receipt) == proof["receipts"][name]
            assert stamp["plan"] == proof["plan"] and stamp["code"] == proof["script"]
            assert all(digest(directory / k) == v for k, v in stamp["files"].items())
            result = tab(directory / "accounts.csv")
            errors.extend(tab(directory / "missing.csv").values.tolist())
            checks.append(tab(directory / "controls.csv"))
            basket = tab(directory / "coins.csv")
            cols = ["年", "递补", "启动", "延迟", "复投", "版本"]
            agg = basket.groupby(cols, sort=False).净收益.sum()
            np.testing.assert_allclose(
                agg.reindex(result.set_index(cols).index), result.净收益, atol=1.0e-6, rtol=0.0
            )
            accounts.append(result)
            money.append(basket)
            with np.load(directory / "hourly.npz", allow_pickle=False) as data:
                x = data["net"]
            assert x.shape == (len(result), LENGTH[y]) and np.isfinite(x).all()
            day = x.reshape(len(x), -1, 24).sum(2)
            nav = 10000 + np.column_stack([np.zeros(len(x)), x.cumsum(1)])
            assert nav.min() > 0
            for label, v in [
                ("净收益", x.sum(1)),
                ("每小时", x.mean(1)),
                ("最差小时", x.min(1)),
                ("最差日", day.min(1)),
                ("最大回撤", 100 * (1.0 - nav / np.maximum.accumulate(nav, axis=1)).max(1)),
            ]:
                np.testing.assert_allclose(v, result[label], atol=1.0e-6, rtol=0.0)
            for row in result.itertuples():
                assert row.年 == y and row.递补 == o and row.启动 == phase and row.方法 == choices[row.版本]
                key = y, o, phase, row.延迟, row.复投, row.版本
                assert key not in net
                net[key] = x[row.Index]
    controls = pd.concat(checks, ignore_index=True)
    assert (
        len(controls) == 120 and controls.逐时最大误差.max() <= 1e-6 and controls.成本差.abs().max() <= 1.0e-6
    )
    assert len(errors) == proof["failed"] and len(net) == proof["valid"]
    return (
        choices,
        pd.concat(accounts, ignore_index=True),
        pd.concat(money, ignore_index=True),
        net,
        errors,
        proof,
        controls,
    )


def intervals(series, block):
    rng = np.random.default_rng(1798380000 + block)
    k = series[0].shape[1]
    values = np.zeros((9999, k))
    n = sum(len(r) for r in series)
    for days in series:
        m = len(days)
        complete, remain = divmod(m, block)
        prefix = np.vstack([np.zeros((1, k)), np.vstack((days, days[:block])).cumsum(0)])
        for left in range(0, len(values), 499):
            count = min(499, len(values) - left)
            starts = rng.integers(m, size=(count, complete))
            dist = (prefix[starts + block] - prefix[starts]).sum(axis=1)
            if remain:
                starts = rng.integers(m, size=count)
                dist += prefix[starts + remain] - prefix[starts]
            values[left : left + count] += dist
    values /= n * 24
    mean = np.vstack(series).mean(0) / 24.0
    std = values.std(axis=0, ddof=1)
    scale = np.maximum(1.0e-15, std)
    crit = np.quantile(((mean - values) / scale).max(1), 0.95)
    return np.column_stack((np.quantile(values, [0.025, 0.975], axis=0).T, mean - crit * std))


def score(tag, script):
    choices, df, coins, net, errors, proof, controls = validate(tag, script)
    folder = HOME / tag
    out = folder / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    saved = {}

    def save(title, cols, rows):
        names = cols.split()
        assert all(len(r) == len(names) for r in rows)
        f = out / f"{title}.csv"
        clean = [
            [round(float(v), 9) if isinstance(v, (float, np.floating)) else v for v in row] for row in rows
        ]
        write_csv(f, names, clean)
        saved[f.name] = digest(f)

    save("incomplete", "年 递补 启动 延迟 复投 版本 方法 原因", errors)
    slots = {}
    for flag in (0, 1):
        slots[flag] = [i for i in range(len(choices)) if sum(1 for k in net if k[-2:] == (flag, i)) == 60]
        assert 0 in slots[flag]
    totals = []
    annual = []
    events = []
    traces = []
    for flag in (0, 1):
        ids = slots[flag]
        sheets = {}
        for y, o in CASES:
            amounts = np.stack([[net[y, o, p, delay, flag, i] for i in ids] for p, delay in ORDERS], axis=0)
            delta = amounts - amounts[:, :1]
            sheets[y, o] = amounts, delta
            for pos, i in enumerate(ids):
                byref = df[(df.年 == y) & (df.递补 == o) & (df.复投 == flag) & (df.版本 == i)]
                old = df[(df.年 == y) & (df.递补 == o) & (df.复投 == flag) & (df.版本 == 0)]
                row = amounts[:, pos]
                gap = delta[:, pos]
                hits = gap.mean(1)
                gain = row.mean(0).reshape(-1, 24).sum(1)
                days = gap.mean(0).reshape(-1, 24).sum(1)
                dates = pd.date_range(f"{y}-01-01", periods=len(days))
                monthly = pd.DataFrame(dict(净收益=gain, 增量=days), index=dates).resample("MS").sum()
                events.extend(
                    [[str(t)[:7], o, flag, i, choices[i], v.净收益, v.增量] for t, v in monthly.iterrows()]
                )
                portfolio = (
                    coins[(coins.年 == y) & (coins.递补 == o) & (coins.版本 == i) & (coins.复投 == flag)]
                    .groupby("合约")
                    .净收益.sum()
                    / 12
                )
                assert abs(portfolio.sum() - row.mean(0).sum()) < 1e-5
                traces.extend([[y, o, flag, i, choices[i], k, value] for k, value in portfolio.items()])
                annual.append(
                    [
                        y,
                        o,
                        flag,
                        i,
                        choices[i],
                        row.shape[1],
                        row.mean(),
                        gap.mean(),
                        hits.min(),
                        hits.max(),
                        int((hits > 0).sum()),
                        row.mean(1).min(),
                        byref.最大回撤.max(),
                        byref.最差日.min(),
                        row.min(),
                        byref.平均持仓.mean(),
                        byref.交易成本.sum() / row.size,
                        byref.资金费.sum() / row.size,
                        byref.调仓额.sum() / row.size,
                        (old.交易成本.sum() - byref.交易成本.sum()) / row.size,
                        (old.资金费.sum() - byref.资金费.sum()) / row.size,
                        byref.成交数.sum(),
                        byref.部分.sum(),
                        byref.未成交.sum(),
                        portfolio.idxmax(),
                        portfolio.max(),
                        (gain.sum() - portfolio.max()) / row.shape[1],
                        (gain.sum() - np.sort(gain)[-3:].sum()) / row.shape[1],
                        int((monthly.净收益 > 0).sum()),
                        int((monthly.增量 > 0).sum()),
                    ]
                )
        all_delta = np.concatenate([d[1] for (y, o), d in sheets.items() if o == 0], axis=2)
        series = [d[1].mean(0).reshape(len(ids), -1, 24).sum(2).T for (y, o), d in sheets.items() if o == 0]
        low7 = intervals(series, 7)
        low28 = intervals(series, 28)
        raw = np.concatenate([d[0] for (y, o), d in sheets.items() if o == 0], axis=2)
        assert raw.shape == (12, len(ids), 34896)
        baseline = df[(df.递补 == 0) & (df.复投 == flag) & (df.版本 == 0)]
        for j, i in enumerate(ids):
            a = df[(df.递补 == 0) & (df.复投 == flag) & (df.版本 == i)]
            pieces = [r for r in annual if r[1:4] == [0, flag, i]]
            base = raw[:, j]
            gain = all_delta[:, j]
            adj = base.mean()
            diff = gain.mean()
            tail = np.concatenate([sheets[y, 0][1][:, j] for y in (2025, 2026)], axis=1).mean()
            other = np.concatenate([sheets[y, int(y == 2026)][1][:, j] for y in LENGTH], axis=1).mean()
            rerun = sheets[2026, 1][1][:, j].mean()
            days = base.mean(0).reshape(-1, 24).sum(1)
            differences = gain.mean(0).reshape(-1, 24).sum(1)
            stress = bool(
                diff > 0
                and tail > 0
                and a.最大回撤.max() <= baseline.最大回撤.max() + 1.0e-8
                and a.最差日.min() >= baseline.最差日.min() - 1.0e-8
            )
            totals.append(
                [
                    flag,
                    i,
                    choices[i],
                    adj,
                    diff,
                    tail,
                    other,
                    rerun,
                    int((np.array([r[7] for r in pieces]) > 0).sum()),
                    int((gain.mean(1) > 0).sum()),
                    int((gain.reshape(6, 2, -1).mean((1, 2)) > 0).sum()),
                    gain.mean(1).min(),
                    gain[::2].mean(),
                    gain[1::2].mean(),
                    a.最大回撤.max(),
                    a.最差日.min(),
                    a.最差小时.min(),
                    np.average(a.平均持仓, weights=a.小时),
                    a.交易成本.sum() / base.size,
                    a.资金费.sum() / base.size,
                    a.调仓额.sum() / base.size,
                    (baseline.交易成本.sum() - a.交易成本.sum()) / base.size,
                    (baseline.资金费.sum() - a.资金费.sum()) / base.size,
                    sum(r[28] for r in pieces),
                    sum(r[29] for r in pieces),
                    sum(r[26] * r[5] for r in pieces) / 34896,
                    sum(r[27] * r[5] for r in pieces) / 34896,
                    (differences.sum() - np.sort(differences)[-10:].sum()) / 34896,
                    min(r[6] for r in pieces),
                    np.mean(np.sort(days)[: int(np.ceil(0.05 * len(days)))]),
                    *low7[j],
                    *low28[j],
                    int(stress),
                ]
            )
    save(
        "annual",
        "年 递补 复投 版本 方法 小时 每小时 增量 最小增量 最大增量 改善路径 最低每小时 最大回撤 最差日 最差小时 平均持仓 交易成本 资金费 调仓金额 节省交易成本 节省资金费 成交数 部分 未成交 首要合约 首要贡献 扣首要合约 扣最佳三天 盈利月 改善月",
        annual,
    )
    save("months", "月份 递补 复投 版本 方法 净收益 增量", events)
    save("assets", "年 递补 复投 版本 方法 合约 净收益", traces)
    save(
        "comparison",
        "复投 版本 方法 每小时 增量 后两年增量 递补后四年增量 递补年增量 改善年 改善路径 改善起点 最低增量 延迟180增量 延迟600增量 最大回撤 最差日 最差小时 平均持仓 交易成本 资金费 调仓金额 节省交易成本 节省资金费 盈利月 改善月 扣首要合约 扣最佳三天 剔除增量最大的十天 最低年均 最差百分之五日均值 七日下限 七日上限 七日校正下限 二十八日下限 二十八日上限 二十八日校正下限 通过收益风险筛选",
        totals,
    )
    item = read(folder / "receipts.json")
    frozen(
        out / "report.json",
        dict(
            score=digest(Path(__file__)),
            input=digest(folder / "receipts.json"),
            plan=proof["plan"],
            files=saved,
            controls=len(controls),
            max_hour_error=round(float(controls.逐时最大误差.max()), 10),
            started=item["start"],
            finished=item["finish"],
            hours=34896,
            valid=item["valid"],
            failed=len(errors),
            live=False,
        ),
    )
    for flag in (0, 1):
        print(
            flag,
            [
                (r[1], round(r[3], 5), round(r[14], 3), r[-1])
                for r in sorted([r for r in totals if r[0] == flag], key=lambda r: -r[3])[:4]
            ],
        )
    print(
        "秒数",
        (item["finish"] - item["start"]) / 1000,
        "可用",
        len(net),
        "未完成",
        len(errors),
        "校准",
        len(controls),
    )


if __name__ == "__main__":
    score(*sys.argv[1:])
