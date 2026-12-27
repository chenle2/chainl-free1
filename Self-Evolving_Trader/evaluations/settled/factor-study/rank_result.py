import csv
import numpy as np
from pathlib import Path

folder = Path("evaluations/settled/factor-study")


def rows(file):
    return list(csv.reader((folder / (file + ".csv")).open(encoding="utf-8-sig")))[1:]


v = rows("position-ranking")
values = {tuple(r[:4]): np.asarray(r[4:14], float) for r in v}
levels = list(dict.fromkeys(r[0] for r in v))
previous = {}
for row in rows("entry-annual"):
    if row[0].startswith("confirm-adaptive-"):
        prior = row[3] if row[4] == "常规" else {"延迟": "later", "高成本": "stress"}[row[4]]
        previous[row[1], row[2], prior] = np.array(row[5:15], float)
checks = 0
for (rule, y, cap, t), result in values.items():
    if rule == "original":
        np.testing.assert_allclose(result, previous[y, cap, t], atol=1.0e-6, rtol=1.0e-8)
        checks += 1
print("reference", checks)
output = []
years = ("2023", "2024", "2025", "2026", "latest")
for cap in ("固定", "复投"):
    for rule in levels:
        effects = []
        for year in years:

            def paths(variant):
                return np.stack([values[variant, year, cap, str(i)] for i in range(144)])

            new = paths(rule)
            base = paths("original")
            diff = new[:, 1] - base[:, 1]
            impact = [
                np.median(new[:, 1]),
                np.median(diff),
                diff.mean(),
                int(sum(diff > 1.0e-7)),
                np.median(new[:, 2]),
                np.median(base[:, 2]),
                np.median(new[:, 4] - base[:, 4]),
                np.mean((new[:, 6] - base[:, 6]) / base[:, 0]),
                np.mean((new[:, 7] - base[:, 7]) / base[:, 0]),
                *[
                    values[rule, year, cap, k][1] - values["original", year, cap, k][1]
                    for k in ("stress", "later")
                ],
            ]
            output.append([rule, year, cap, *impact])
            effects.append(round(float(diff.mean()), 4))
        if cap == "固定":
            print(rule, effects)
with (folder / "position-ranking-summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(
        [
            "组合",
            "时段",
            "仓位",
            "每小时中位数",
            "配对增量中位数",
            "配对增量均值",
            "跑赢基准的启动时点数",
            "最大回撤中位数 %",
            "基准回撤中位数 %",
            "各自最佳三日归零后的配对增量中位数",
            "交易成本增量均值",
            "资金费净支出增量均值",
            "提高成本整点增益",
            "延迟信号整点增益",
        ]
    )
    writer.writerows(output)
