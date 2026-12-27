from __future__ import annotations
from pathlib import Path
import hashlib, json, itertools, math
import numpy as np, pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import frozen, read

BASE = Path("evaluations/settled/factor-study/iteration/minute-fills")
FOLDER = BASE / "neutral-cap"
SAMPLES = ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1))
STRATEGIES = ("positions-6h", "relative-ratio-buffer")
CASES = ("原规则", "等比例调整", "优先保留原仓", "按原分数递补", "按成交量递补")


def records(tier):
    proof = read(FOLDER / tier / "report.json")
    assert proof["plan"] == digest(BASE / "neutral-cap.json") and proof["data"] == digest(
        BASE / "refit-2023.json"
    )
    assert all(digest(FOLDER / tier / q) == h for q, h in proof["parts"].items())
    out, parts = [], []
    for y, m in SAMPLES:
        tag = f"{y}-{m}-"

        def rows(name):
            return pd.read_csv(FOLDER / tier / (tag + name + ".csv"))

        r, c, shifts, missed = [rows(k) for k in ("performance", "coins", "actions", "errors")]
        net = np.load(FOLDER / tier / (tag + "hourly.npz"), allow_pickle=False)["hourly"]
        keys = r.columns[:7].tolist()
        settings = (0, 60, 180) if tier == "regular" else (180, 600)
        assert not len(missed) and not r.duplicated(keys).any() and not c.duplicated(keys + ["合约"]).any()
        assert set(map(tuple, r[keys].values)) == set(
            itertools.product([y], [m], STRATEGIES, [tier], range(6), settings, range(5))
        )
        indexed = r.set_index(keys)
        assert (
            net.shape == (len(r), {2023: 8760, 2024: 8784, 2025: 8760, 2026: 8592}[y])
            and np.isfinite(net).all()
        )
        if m:
            assert not (c.合约 == "LABUSDT").any()
        np.testing.assert_allclose(net.sum(1), r.净收益, rtol=0, atol=1.0e-6)
        np.testing.assert_allclose(net.mean(1), r.每小时, rtol=0, atol=1.0e-7)
        np.testing.assert_allclose(
            c.groupby(keys).净收益.sum().reindex(indexed.index), indexed.净收益, atol=1.0e-6, rtol=0
        )
        np.testing.assert_array_equal(
            shifts.groupby(keys).size().reindex(indexed.index, fill_value=0), indexed.限制次数
        )
        assert (shifts.修订后偏差.abs() <= shifts.原偏差.abs() + 1.0e-6).all()
        nav = 10000.0 + np.column_stack((np.zeros(len(net)), np.cumsum(net, 1)))
        np.testing.assert_allclose(
            r.最大回撤, 100 * (1 - nav / np.maximum.accumulate(nav, 1)).max(1), rtol=0, atol=1.0e-6
        )
        d = net.reshape(len(r), -1, 24).sum(2)
        np.testing.assert_allclose(r.最差日, d.min(1), rtol=0, atol=1.0e-6)
        months = pd.date_range(str(y) + "-01-01", periods=d.shape[1]).month
        if tier == "regular":
            prev = BASE / "ranking-pace" / (str(y) + "-no-lab" if m else str(y))
            raw = pd.read_csv(prev / "annual.csv")
            dp = np.load(prev / "pnl.npz", allow_pickle=False)["values"]
            for name in STRATEGIES:
                first = raw[raw.模型 == name].sort_values(["起点", "延迟"])
                same = r[(r.策略 == name) & (r.规则 == 0)].sort_values(["启动", "延迟"])
                np.testing.assert_allclose(d[same.index], dp[first.index], atol=1.0e-6, rtol=0)
        rng = np.random.default_rng(20261227)
        length = d.shape[1]
        picks = (rng.integers(0, length, size=(4000, (length + 27) // 28, 1)) + np.arange(28)).reshape(
            4000, -1
        )[:, :length] % length
        for name in STRATEGIES:
            block = r[r.策略 == name]
            for lag, z in (
                [("常规", block)]
                if tier == "regular"
                else [(str(h), block[block.延迟 == h]) for h in settings]
            ):
                groups = [z[z.规则 == i].sort_values(["启动", "延迟"]) for i in range(5)]
                base = groups[0]
                keycols = ["启动", "延迟"]
                for i, arm in enumerate(groups):
                    assert np.array_equal(base[keycols].values, arm[keycols].values)
                    absolute = arm.每小时.mean()
                    diff = net[arm.index] - net[base.index]
                    delta = diff.mean()
                    loss = net[base.index] < 0.0
                    saved = diff[loss].sum() / diff.size
                    profitable = diff[~loss].sum() / diff.size
                    paths = diff.mean(1)
                    days = (d[arm.index] - d[base.index]).mean(0)
                    intervals = np.quantile(days[picks].mean(1) / 24, [0.025, 0.975])
                    assert (
                        abs(saved + profitable - delta) < 1.0e-7
                        and abs(delta + base.每小时.mean() - absolute) < 1.0e-7
                    )
                    head = [name, y, m, lag, i, CASES[i]]
                    shifts_month = [days[months == j].sum() for j in range(1, 13)]
                    out.append(
                        [
                            *head,
                            len(arm),
                            absolute,
                            delta,
                            (paths > 1.0e-7).sum(),
                            (paths < -1.0e-7).sum(),
                            paths.min(),
                            paths.max(),
                            sum(x > 1.0e-7 for x in shifts_month),
                            *intervals,
                            arm.最大回撤.mean(),
                            arm.最大回撤.mean() - base.最大回撤.mean(),
                            arm.最差日.min(),
                            arm.平均单边敞口.mean(),
                            arm.最高单边敞口.max(),
                            arm.平均持仓.mean(),
                            arm.交易成本.mean() - base.交易成本.mean(),
                            arm.资金费.mean() - base.资金费.mean(),
                            arm.限制次数.mean(),
                            saved,
                            profitable,
                        ]
                    )
                    for j, val in enumerate(shifts_month, 1):
                        parts.append([*head, j, val])
        print(y, m, tier, len(r), len(shifts), int(r.成交数.sum()), flush=True)
    return out, parts


def main():
    raw, dates = records("regular")
    extra, later = records("pressure")
    keys = "模型 年 排除LAB 压力 编号 方法".split()
    frame = pd.DataFrame(
        raw + extra,
        columns=keys
        + " 路径数 每小时 增益 改善路径 盈利减少路径 最低增量 最高增量 改善月份 区间下 区间上 平均回撤 回撤变化 最差日 平均单边敞口 最高单边敞口 平均持仓 成本差 资金费差 受限次数 原亏损段净变化 原盈利或持平段净变化".split(),
    )
    results = []
    for (name, index), subset in frame[frame.编号 != 0].groupby(["模型", "编号"]):
        f = subset[subset.压力 == "常规"]
        assert len(f) == 5 and len(subset) == 15
        eligible = bool(f.增益.min() > 0 and f.回撤变化.max() <= 1.0)
        pressure = eligible and bool(subset.增益.min() > 0)
        results.append(
            [
                name,
                index,
                CASES[index],
                f.增益.min(),
                f.回撤变化.max(),
                subset.增益.min(),
                int(eligible),
                int(pressure),
            ]
        )
    proof = {}
    for name, payload in [
        ("paired", frame),
        ("periods", pd.DataFrame(dates + later, columns=keys + ["月", "增量"])),
        (
            "checks",
            pd.DataFrame(
                results,
                columns=[
                    "模型",
                    "编号",
                    "方法",
                    "最小增量",
                    "最大回撤变化",
                    "含压力最小增量",
                    "常规通过",
                    "压力通过",
                ],
            ),
        ),
    ]:
        file = FOLDER / (name + ".csv")
        payload.to_csv(file, encoding="utf-8-sig", float_format="%.9f", index=False, lineterminator="\n")
        proof[file.name] = digest(file)
    frozen(
        FOLDER / "verified.json",
        dict(
            plan=digest(BASE / "neutral-cap.json"),
            outputs=proof,
            inputs={m: digest(FOLDER / m / "report.json") for m in ("regular", "pressure")},
        ),
    )
    print(results)


if __name__ == "__main__":
    main()
