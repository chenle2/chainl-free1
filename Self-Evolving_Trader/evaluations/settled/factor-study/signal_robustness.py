import numpy as np
import pandas as pd
from pathlib import Path

path = Path("evaluations/settled/factor-study/iteration/classification")
raw = pd.read_csv(path / "deferral.csv")
main = raw[raw.情景 == "常规"]
base = main[main.门槛 == "对照"].pivot(index="月", columns="账户", values="净收益")
candidates = main[main.门槛 != "对照"].pivot(index="月", columns=["账户", "门槛", "延迟"], values="净收益")
assert base.shape == (36, 74) and candidates.shape == (36, 1924) and base.index.equals(candidates.index)
cash = candidates.to_numpy() - base[candidates.columns.get_level_values(0)].to_numpy()
hours = main.groupby("月").时长.mean().to_numpy()
assert np.all(np.isfinite(cash))
rate = cash.sum(0) / hours.sum()
residual = cash - hours[:, None] * rate
assert np.max(abs(residual.sum(0))) < 1.0e-6
rows = []
for block in (2, 3, 6):
    rng = np.random.default_rng(462359 + block)
    count = 10000
    n = len(base)
    indices = rng.integers(0, n, (count, n // block))
    dates = ((indices[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(count, n)
    w = np.zeros((count, n), dtype=float)
    np.add.at(w, (np.arange(count)[:, None], dates), 1.0)
    boot = (w @ residual) / (w @ hours)[:, None]
    error = np.std(boot, axis=0, ddof=1)
    active = error > 1.0e-9
    scaled = rate / np.where(active, error, 1.0)
    valid = boot / np.where(active, error, 1.0)
    highest = np.max(valid[:, active], axis=1)
    z95 = np.quantile(highest, 0.95)
    for j, (account, strategy, delay) in enumerate(candidates.columns):
        raw_p = (1 + (valid[:, j] >= scaled[j] - 1.0e-10).sum()) / (len(boot) + 1)
        full_p = (1 + (highest >= scaled[j] - 1.0e-10).sum()) / (len(boot) + 1)
        lo = rate[j] - z95 * error[j]
        rows.append(
            [
                account,
                strategy,
                delay,
                block,
                len(rate),
                int(active.sum()),
                rate[j],
                error[j],
                scaled[j],
                raw_p,
                full_p,
                lo,
            ]
        )
    print(
        block,
        "active",
        int(active.sum()),
        "family",
        int(np.sum(rate - z95 * error > 1.0e-7)),
        "threshold",
        round(z95, 3),
        flush=True,
    )
    del boot, valid
table = pd.DataFrame(
    rows,
    columns=[
        "账户",
        "条件",
        "延迟",
        "块长度月",
        "总候选",
        "非退化项",
        "每小时增量",
        "标准误",
        "标准化差额",
        "单项单侧概率",
        "联合控制概率",
        "联合下界",
    ],
)
table.round(8).to_csv(path / "deferral-family.csv", index=False, encoding="utf-8-sig")
test = table[(table.账户 == "original.rate") & (table.条件 == "按星期弱时段") & (table.延迟 == -1)]
print(test.round(5).to_string(index=False))
print(table[table.块长度月 == 3].nsmallest(3, "联合控制概率").round(4).to_string(index=False))
