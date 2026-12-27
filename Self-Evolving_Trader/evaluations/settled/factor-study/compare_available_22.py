from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.basket import timestamp, utc
from audit_cash_2022 import HOME, matches

KEY = "2d15dcd9e67cff838555ff0847f20cd84fb5daadcbd6ad56bb46d2778b714b33"
OUT = HOME / "complete-signal"
FUND = HOME / "sizing"
LABELS = ("月初等待", "缺少完整信号", "具备完整信号")
MODELS = ("regime-half", "relative-ratio-buffer")
NAMES = ["情景", "延迟", "启动", "策略", "资金上限"]


def complete():
    gap = pd.read_csv(HOME / "strategy-inputs/gaps.csv")
    stamps = np.arange(timestamp("2022-01-01"), timestamp("2023-01-01"), 3600)
    coverage = np.zeros((6, len(stamps)), np.int8)
    missed = set(gap.时间)
    assert len(missed) == len(gap) == 7245
    kept = []
    counts = []
    for m in range(1, 13):
        start = timestamp(f"2022-{m:02}-01")
        end = timestamp(f"2022-{m + 1:02}-01") if m < 12 else timestamp("2023-01-01")
        ix = stamps.searchsorted(start)
        duration = (end - start) // 3600
        bad = 0
        for k in range(duration):
            when = utc(start + k * 3600)
            ready = when not in missed
            phase = k % 6
            coverage[phase, ix + k : ix + min(k + 6, duration)] = 2 if ready else 1
            if not ready:
                bad += 1
            if ready and k + 6 <= duration:
                kept.append((phase, when))
        counts.append(
            [m, duration, bad, duration - bad, len([r for r in kept if r[1][:7] == utc(start)[:7]])]
        )
    assert int(np.sum(coverage == 0)) == 12 * 15
    assert sum(v[3] for v in counts) == 1515
    return coverage, set(kept), counts


def verify():
    info = read(OUT / "proof.json")
    trial = read(FUND / "registry.json")
    assert info["plan"] == KEY == digest(HOME.parent / "observed-turns-2022.json")
    assert info["strategy"] == trial["registry"] == digest(HOME / "strategy-inputs/registry.json")
    assert info["code"] == digest(Path(__file__).with_name("observed_winter.py"))
    assert all(digest(OUT / k) == v for k, v in info["files"].items())
    assert all(digest(FUND / k) == v for k, v in trial["files"].items())
    original = pd.read_csv(FUND / "accounts.csv")
    with np.load(FUND / "roll.npz", allow_pickle=False) as archive:
        reference = archive["net"]
    with np.load(OUT / "hourly.npz", allow_pickle=False) as archive:
        hourly = archive["net"]
    index = pd.read_csv(OUT / "index.csv")
    a = pd.read_csv(OUT / "hours.csv")
    short = pd.read_csv(OUT / "independent.csv")
    errors = pd.read_csv(OUT / "issues.csv")
    assert len(a) == 180 and len(index) == 60 and not index.duplicated(NAMES).any()
    assert hourly.shape == (60, 8760) and np.isfinite(hourly).all()
    assert len(errors) == info["missing"] and len(short) == info["independent"]
    assert not short.duplicated(NAMES + ["开始时间"]).any()
    matched = original.set_index(NAMES).loc[index.set_index(NAMES).index].reset_index()
    joined = original.reset_index().set_index(NAMES).loc[index.set_index(NAMES).index]["index"]
    matches(reference[joined.to_numpy()], hourly)
    for name in ("净收益", "交易成本", "资金费净支出"):
        matches(a.groupby(NAMES)[name].sum().reindex(index.set_index(NAMES).index), matched[name])
    matches(a.groupby(NAMES).小时.sum(), np.full(60, 8760))
    masks, support, counts = complete()
    labels = a.set_index(NAMES + ["类别"])
    for i, r in index.iterrows():
        days = masks[r.启动]
        for k, mode in enumerate(LABELS):
            item = labels.loc[tuple(r[name] for name in NAMES) + (mode,)]
            result = hourly[i, days == k]
            assert len(result) == item.小时 and abs(result.sum() - item.净收益) < 1e-6
    matches(short.费用前收益 - short.交易成本 - short.资金费净支出, short.净收益)
    all_records = pd.concat([short[NAMES + ["开始时间"]], errors[NAMES + ["开始时间"]]])
    assert len(all_records) == len(support) * 10
    for _, v in all_records.groupby(["情景", "延迟", "策略"]):
        assert set(zip(v.启动, v.开始时间)) == support
    return a, short, errors, counts


def store(name, header, rows):
    def value(v):
        if isinstance(v, (float, np.floating)):
            assert math.isfinite(v)
            return round(float(v), 8) or 0.0
        return v

    f = OUT / (name + ".csv")
    cols = header.split()
    assert all(len(r) == len(cols) for r in rows)
    write(f, cols, [[value(z) for z in r] for r in rows])
    return f.name, digest(f)


def main():
    groups, cases, errors, monthly = verify()
    pieces = []
    entries = []
    paired = []
    by_month = []
    for tier in ("regular", "pressure"):
        for uid in MODELS:
            observed = groups[(groups.情景 == tier) & (groups.策略 == uid)]
            n = len(observed) // 3
            for label in LABELS:
                row = observed[observed.类别 == label]
                period = int(row.小时.sum())
                assert period > 0
                pieces.append(
                    [
                        tier,
                        uid,
                        label,
                        n,
                        period / n,
                        row.有仓小时.sum() / period * 100,
                        row.持仓总和.sum() / period,
                        row.净收益.sum() / n,
                        row.净收益.sum() / period,
                        row.交易成本.sum() / period,
                        row.资金费净支出.sum() / period,
                    ]
                )
            play = cases[(cases.情景 == tier) & (cases.策略 == uid)]
            assert len(play) > 0
            entries.append(
                [
                    tier,
                    uid,
                    play.开始时间.nunique(),
                    len(play),
                    play.净收益.mean(),
                    play.净收益.mean() / 6,
                    play.净收益.median(),
                    100.0 * (play.净收益 > 0).mean(),
                    play.费用前收益.mean(),
                    play.交易成本.mean(),
                    play.资金费净支出.mean(),
                    play.净收益.min(),
                    play.净收益.max(),
                    play.最大回撤.max(),
                    int((play.首批持仓 == 0).sum()),
                ]
            )
            for month, s in play.groupby(play.开始时间.str[:7]):
                by_month.append(
                    [
                        tier,
                        uid,
                        month,
                        s.开始时间.nunique(),
                        len(s),
                        s.净收益.mean(),
                        s.交易成本.mean(),
                        s.资金费净支出.mean(),
                        100.0 * (s.净收益 > 0).mean(),
                    ]
                )
        v = (
            cases[cases.情景 == tier]
            .pivot(index=["启动", "延迟", "开始时间"], columns="策略", values="净收益")
            .dropna()
        )
        aligned = v.groupby(level=2).mean()
        diff = aligned[MODELS[0]] - aligned[MODELS[1]]
        paired.append(
            [
                tier,
                len(v),
                len(aligned),
                aligned[MODELS[0]].mean(),
                aligned[MODELS[1]].mean(),
                diff.mean(),
                int((diff > 0).sum()),
                int((diff < 0).sum()),
                diff.min(),
                diff.max(),
            ]
        )
    files = dict(
        [
            store("coverage", "月 完整小时 缺少数据 完整信号 可覆盖六小时起点", monthly),
            store(
                "cumulative",
                "情景 策略 条件 路径 平均小时 有持仓占比 平均持仓 平均净收益 每小时 交易成本每小时 资金费净支出每小时",
                pieces,
            ),
            store(
                "roundtrip",
                "情景 策略 同期起点 回放数 六小时净收益 每小时 六小时中位数 盈利占比 费用前净收益 交易成本 资金费净支出 最差 最好 最大回撤 空仓次数",
                entries,
            ),
            store(
                "paired",
                "情景 配对数 同期起点 反弹减半 优先留仓 每六小时差 正差数 负差数 最差差值 最高差值",
                paired,
            ),
            store(
                "conditional",
                "情景 策略 月份 可用时刻 回放数 平均每次净收益 交易成本 资金费净支出 盈利占比",
                by_month,
            ),
        ]
    )
    frozen(
        OUT / "summary.json",
        dict(
            input=digest(OUT / "proof.json"),
            source=digest(Path(__file__)),
            controls=digest(FUND / "registry.json"),
            tables=files,
            open_cases=len(cases),
            missing=len(errors),
        ),
    )
    print("完整核对", len(cases), len(errors), sum(r[-1] for r in monthly))
    print(paired)
    print([r[:7] for r in entries if r[0] == "pressure"])


if __name__ == "__main__":
    main()
