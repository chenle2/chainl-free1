from pathlib import Path
import numpy as np
import pandas as pd
from sim.rate_audit import write_csv

P = Path("evaluations/settled/factor-study")
paths = pd.read_csv(P / "decomposition-paths.csv")
coins = pd.read_csv(P / "decomposition-assets.csv")
tests = [
    ("2023至2025", "2023-01", "2026-01"),
    ("2026", "2026-01", "2027-01"),
    ("最近85天", "2026-10", "2027-01"),
]
tests.extend((str(n), str(n) + "-01", str(n + 1) + "-01") for n in (2023, 2024, 2025))
results = []
distribution = []
for stamp, begin, end in tests:
    group = paths[paths.月份.ge(begin) & paths.月份.lt(end)]
    holdings = coins[coins.月份.ge(begin) & coins.月份.lt(end)]
    by_coin = holdings.groupby(["策略", "周期", "合约"])[
        ["价格损益", "交易成本", "资金费支出", "净收益", "换仓额", "累计名义仓位"]
    ].sum()
    for (model, period), data in group.groupby(["策略", "周期"]):
        original = data[data.情景.eq("正常")]
        detailed = by_coin.loc[(model, period)].sort_values("净收益", ascending=False)
        hours = original.总小时.sum()
        assert np.allclose(
            detailed[["交易成本", "资金费支出", "净收益", "换仓额", "累计名义仓位"]].sum().to_numpy(),
            original[["成本", "资金费支出", "净收益", "换仓额", "累计名义仓位"]].sum().to_numpy(),
            atol=1.0e-6,
        )
        assert len(original.启动小时.unique()) == period
        monthly = original.groupby("月份").净收益.mean()
        speed = original.groupby("启动小时").净收益.sum() * period / hours
        best = detailed.index[0]
        worst = detailed.index[-1]
        headline = detailed.sum() / hours
        rates = [data[data.情景.eq(k)].净收益.sum() / hours for k in ("正常", "增加成本", "信号延迟")]
        results.append(
            [
                model,
                period,
                stamp,
                hours // period,
                *rates,
                headline.价格损益,
                headline.交易成本,
                headline.资金费支出,
                headline.累计名义仓位,
                speed.min(),
                speed.max(),
                int(sum(speed > 0)),
                int(sum(monthly > 0)),
                len(monthly),
                best,
                detailed.净收益.iloc[0] / hours,
                worst,
                detailed.净收益.iloc[-1] / hours,
                detailed.净收益.iloc[1:].sum() / hours,
                detailed.净收益.iloc[3:].sum() / hours,
                detailed.净收益.nlargest(3).sum() / max(1, detailed.净收益.clip(lower=0).sum()),
                original.回撤.max(),
                (monthly.sum() - monthly.max()) * period / hours,
            ]
        )
        for name, v in detailed.iterrows():
            distribution.append([model, period, stamp, name, *list(v / hours)])
write_csv(
    P / "factor-era.csv",
    [
        "策略",
        "调仓小时",
        "时段",
        "自然小时",
        "净收益每小时",
        "提高成本每小时",
        "延迟后每小时",
        "行情毛收益每小时",
        "交易成本每小时",
        "资金费支出每小时",
        "平均名义占用",
        "最差起点",
        "最佳起点",
        "盈利起点",
        "盈利月份",
        "月数",
        "最高贡献合约",
        "最高贡献每小时",
        "最低贡献合约",
        "最低贡献每小时",
        "剔除最高贡献每小时",
        "剔除前三每小时",
        "前三占总正贡献比例",
        "最差月回撤 %",
        "最佳月归零每小时",
    ],
    results,
)
write_csv(
    P / "factor-coins.csv",
    [
        "策略",
        "调仓小时",
        "时段",
        "合约",
        "价格损益每小时",
        "交易成本每小时",
        "资金费支出每小时",
        "净收益每小时",
        "换仓额每小时",
        "平均持仓",
    ],
    distribution,
)
print("entries", len(results), len(distribution))
