from iteration_walk import STAGE
from sim.regime_report import report
from sim.rate_audit import write_csv
from sim.basket import utc
import numpy as np
from pathlib import Path

OUT = Path("evaluations/live/iterations")
r = report(STAGE, OUT, 5000, 805321)
groups = r["accounts"]
rows = []
for g in groups:
    for m in g["comparisons"]:
        rows.append(
            [
                g["uid"],
                utc(g["first"]),
                utc(g["end"]),
                m["name"],
                m["months"],
                m["hours"],
                m["base"],
                m["result"],
                m["increment"],
                m["lower"],
                m["upper"],
                m["stress"],
                m["later"],
                m["base_mdd"] * 100.0,
                m["mdd"] * 100.0,
                m["win_months"],
                m["loss_reduction"],
                m["forgone"],
                m["idle_contribution"],
                m["concentration"],
                m["active"],
                g["revisions"],
                g["reversals"],
                "通过" if m["qualified"] else "继续研究",
                "、".join(m["failed"]),
            ]
        )
write_csv(
    OUT / "paired.csv",
    [
        "策略",
        "开始 UTC",
        "结束 UTC",
        "版本",
        "验证月份",
        "小时数",
        "对照每小时净收益",
        "改动每小时净收益",
        "每小时增量",
        "配对区间下界",
        "配对区间上界",
        "加成本增量",
        "信息晚一小时增量",
        "原最差月内回撤 %",
        "改动最差月内回撤 %",
        "改善月数",
        "亏损时段增量",
        "盈利时段舍弃",
        "原零收益时段增量",
        "正增量最大月占比",
        "平均名义持仓",
        "假设修订次数",
        "判断有过反向的次数",
        "历史筛选",
        "未通过项",
    ],
    rows,
)
for i in range(3):
    a = [q["comparisons"][i] for q in groups]
    print(
        a[0]["name"],
        sum(s["increment"] > 0 for s in a),
        sum(s["result"] > 0 for s in a),
        sum(s["qualified"] for s in a),
        np.round(np.median([s["increment"] for s in a]), 4),
    )
