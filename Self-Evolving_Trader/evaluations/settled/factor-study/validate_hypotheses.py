from pathlib import Path
import numpy as np, pandas as pd

p = Path("evaluations/settled/factor-study/iteration/weekday")
new = pd.read_csv(p / "conflict.csv")
old = pd.read_csv(p / "trader-features.csv")
normal = new[(new["情景"] == "常规") & (new.月 >= "2024-01")]
earlier = old[(old["情景"] == "常规") & (old.月 >= "2024-01")]
values = {}
for key, table in earlier.groupby("调仓"):
    ref = table[table.特征 == "固定规则"].groupby("月").净收益.mean()
    for (name, k), part in table[table.特征 != "固定规则"].groupby(["特征", "强度"]):
        values[key + name + str(k)] = (part.groupby("月").净收益.mean() - ref).to_numpy()
r = normal[normal.方法 == "仅动量与资金费"].groupby("月").收益.mean()
for method, trial in normal.groupby("方法"):
    v = (trial.groupby("月").收益.mean() - r).to_numpy()
    if all(not np.allclose(v, x, atol=1.0e-6, rtol=0) for x in values.values()) and np.max(abs(v)) > 1.0e-7:
        values[method] = v
x = np.stack(list(values.values()), axis=1)
h = normal.groupby("月").小时.mean().to_numpy()
mu = x.sum(0) / h.sum()
z = x - h[:, None] * mu
target = list(values).index("方向冲突停用")
rows = []
for n in (2, 3, 6):
    rng = np.random.default_rng(32084 + n)
    draw = ((rng.integers(0, 36, (10000, 36 // n))[:, :, None] + np.arange(n)) % 36).reshape(10000, 36)
    counts = np.zeros((len(draw), 36))
    np.add.at(counts, (np.arange(len(draw))[:, None], draw), 1.0)
    t = (counts @ z) / (counts @ h)[:, None]
    se = t.std(0, ddof=1)
    if (se < 1.0e-8).any():
        raise ValueError("无有效样本的配置")
    maxima = (t / se).max(1)
    top = np.quantile(maxima, 0.95)
    for j, rule in enumerate(values):
        p1 = (1 + sum(t[:, j] >= mu[j] - 1.0e-10)) / (len(t) + 1)
        p2 = (1 + sum(maxima >= mu[j] / se[j] - 1.0e-10)) / (len(t) + 1)
        rows.append([rule, n, len(values), mu[j], se[j], p1, p2, mu[j] - top * se[j]])
        if j == target:
            print(
                rule,
                n,
                len(values),
                round(mu[j], 4),
                round(p1, 4),
                round(p2, 4),
                round(mu[j] - top * se[j], 4),
            )
pd.DataFrame(
    rows, columns=["规则", "分组月数", "策略数量", "增量", "标准误", "单独检验", "联合检验", "联合下界"]
).round(8).to_csv(p / "feature-confidence.csv", index=False, encoding="utf-8-sig")
