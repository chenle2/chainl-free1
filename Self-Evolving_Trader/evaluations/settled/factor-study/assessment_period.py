from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from scale_verification import SPLITS, HOME
from rebalance_report import bootstrap

CHOICES = [("regime-half", 2500), ("relative-ratio-buffer", 5000)]
SIZE = 34896


def collect(tier, rows):
    known = read(HOME / "manifest.json")
    days = []
    for delay in SPLITS[tier]:
        k = f"{tier}-{delay}"
        folder = HOME / k
        assert known["sources"][k] == digest(folder / "summary.json")
        spec = read(folder / "summary.json")
        assert spec["errors"] == 0 and all(digest(folder / a) == b for a, b in spec["data"].items())
        data = pd.read_csv(folder / "accounts.csv")
        with np.load(folder / "hours.npz", allow_pickle=False) as z:
            series = z["values"]
            starts = z["offsets"]
        for phase in range(6):
            day = []
            for model, limit in CHOICES:
                chosen = data[
                    (data.策略 == model)
                    & (data.本金 == 10000)
                    & (data.上限 == limit)
                    & (data.起点 == phase)
                    & (data.跨年 == 1)
                ].sort_values("年")
                assert list(chosen.年) == [2023, 2024, 2025, 2026]
                net = np.concatenate([series[starts[i] : starts[i + 1]] for i in chosen.index])
                assert len(net) == SIZE
                daily = net.reshape(-1, 24).sum(1)
                day.append(daily)
                totals = np.r_[0.0, np.cumsum(net)]
                for span in (1, 5, 6, 12, 24, 72, 168, 720, 2160, 4320, 8760):
                    rate = (totals[span:] - totals[:-span]) / span
                    q = np.quantile(rate, [0.05, 0.5, 0.95])
                    rows.append(
                        [
                            tier,
                            delay,
                            phase,
                            model,
                            limit,
                            span,
                            len(rate),
                            float((rate > 0).mean()) * 100.0,
                            rate.min(),
                            *q,
                            rate.max(),
                            rate.mean(),
                        ]
                    )
            days.append(day)
    return np.asarray(days)


def run():
    rows = []
    paths = []
    likelihood = []
    monthly = []
    refs = read(HOME / "manifest.json")
    assert all(digest(HOME / k) == v for k, v in refs["files"].items())
    original = pd.read_csv(HOME / "summary.csv")
    for tier in SPLITS:
        raw = collect(tier, rows)
        data = raw.mean(0)
        daily = np.vstack((np.zeros(data.shape[1]), data[0], data[1], data[0] - data[1]))
        sides = np.split(daily, np.cumsum([365, 366, 365]), axis=1)
        assert sides[-1].shape[1] == 358
        for idx, (label, limit) in enumerate((*CHOICES, ("两者之差", 0)), 1):
            if idx < 3:
                item = original[
                    (original.策略 == label)
                    & (original.上限 == limit)
                    & (original.本金 == 10000)
                    & (original.情景 == tier)
                ]
                assert len(item) == 1 and abs(item.连续每小时.iloc[0] - daily[idx].mean() / 24) < 1.0e-7
            contribution = sides[-1][idx].sum()
            cumulative = daily[idx].sum()
            assert abs(cumulative) > 1.0e-7
            annual = [p[idx].mean() / 24 for p in sides]
            paths.append(
                [
                    tier,
                    label,
                    limit,
                    daily[idx].mean() / 24,
                    daily[idx, :-358].mean() / 24,
                    *annual,
                    100 * contribution / cumulative,
                    (cumulative - np.sort(daily[idx])[-3:].sum()) / SIZE,
                ]
            )
        for width in (7, 28, 60):
            stats = bootstrap(sides, width)
            for idx, (label, limit) in enumerate((*CHOICES, ("两者之差", 0)), 1):
                likelihood.append([tier, label, limit, width, 3000, *stats[idx]])
        block = pd.DataFrame(daily[1:].T, index=pd.date_range("2023-01-01", periods=SIZE // 24, freq="D"))
        for period, g in block.groupby(block.index.to_period("M")):
            monthly.append([tier, str(period), len(g), *(g.sum().to_numpy())])
    df = pd.DataFrame(
        rows,
        columns="情景 延迟 启动 策略 额度 时长 窗口数 盈利窗口比 最差 低分位 中位 高分位 最好 均值".split(),
    )
    summary = []
    for k, v in df.groupby(["情景", "策略", "额度", "时长"]):
        summary.append(
            [
                *k,
                len(v),
                v.盈利窗口比.mean(),
                v.盈利窗口比.min(),
                v.盈利窗口比.max(),
                v.最差.min(),
                v.低分位.mean(),
                v.中位.mean(),
                v.高分位.mean(),
                v.最好.max(),
            ]
        )

    def clean(x):
        if isinstance(x, (np.floating, float)):
            assert math.isfinite(x)
            return round(float(x), 8) or 0.0
        return x

    results = {}
    for file, keys, records in [
        ("periods", df.columns.tolist(), rows),
        (
            "span",
            "情景 策略 上限 时长 路径 平均盈利窗口比 最低盈利窗口比 最高盈利窗口比 最差 第五百分位均值 中位数均值 第九十五百分位均值 最好".split(),
            summary,
        ),
        ("intervals", "情景 策略 上限 区块天数 重抽次数 每小时 低端 高端 同时下限".split(), likelihood),
        (
            "concentration",
            "情景 策略 上限 全期 前三年 第一年 第二年 第三年 第四年 第四年占比 剔除最佳三天".split(),
            paths,
        ),
        ("joint", "情景 月份 天数 反弹减半 优先留仓 差值".split(), monthly),
    ]:
        assert all(len(r) == len(keys) for r in records)
        f = HOME / (file + ".csv")
        write(f, keys, [[clean(x) for x in r] for r in records])
        results[f.name] = digest(f)
    frozen(
        HOME / "horizon.json",
        dict(
            base=digest(HOME / "manifest.json"),
            code=digest(Path(__file__)),
            files=results,
            examples=len(rows),
        ),
    )
    print("核对", len(rows), len(monthly))
    for r in likelihood:
        if r[3] == 28 and r[0] == "pressure":
            print(r)


if __name__ == "__main__":
    run()
