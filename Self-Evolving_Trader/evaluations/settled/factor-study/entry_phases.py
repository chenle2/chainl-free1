from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from weak_report import HOME, RULE, intervals, save


def main():
    f = HOME / "conclusion.json"
    summary = read(f)
    assert summary["plan"] == RULE and all(digest(HOME / k) == v for k, v in summary["files"].items())
    cases = pd.read_csv(HOME / "focus.csv")
    rng = np.random.default_rng(615702)
    metrics = []
    assets = []
    for stamp in (0, 2023, 2024, 2025, 2026, 2027):
        if stamp == 0:
            d = cases[cases.剔除LAB == 0]
        elif stamp == 2027:
            d = cases[cases.剔除LAB == 1]
        else:
            d = cases[(cases.年 == stamp) & (cases.剔除LAB == 0)]
        for h in (1, 6, 10, 46):
            e = d[d.小时 == h]
            for name, u in [
                ("新仓", e[e.新仓 == 1.0]),
                ("续仓", e[e.新仓 == 0.0]),
                ("不同延迟建仓不同", e[(e.新仓 > 0) & (e.新仓 < 1)]),
            ]:
                for previous, rows in [
                    ("首小时亏损", u[u.首小时目标损益 < 0]),
                    ("首小时持平或盈利", u[u.首小时目标损益 >= 0]),
                ]:
                    if rows.empty:
                        continue
                    scores = rows.groupby("目标")[["不动", "减另一只", "分散"]].sum()
                    dominant = scores.不动.idxmax()
                    smaller = rows[rows.目标 != dominant]
                    days = rows.决策时间.str[:10].nunique()
                    timed = rows.groupby(rows.决策时间.str[:10])[["不动", "减另一只", "分散"]].mean()
                    bounds = intervals(rows, rng) if stamp == 0 and h == 6 else [None] * 8
                    descriptions = [2026 if stamp == 2027 else stamp, int(stamp == 2027), h, name, previous]
                    metrics.append(
                        [
                            *descriptions,
                            len(rows),
                            days,
                            len(scores),
                            rows.相对价格.mean(),
                            rows.不动.mean(),
                            rows.减另一只.mean(),
                            rows.分散.mean(),
                            rows.全退.mean(),
                            rows.不动.median(),
                            (rows.不动 > 0).mean(),
                            rows.目标敞口.mean(),
                            rows.对照敞口.mean(),
                            timed.不动.mean(),
                            timed.减另一只.mean(),
                            timed.分散.mean(),
                            dominant,
                            smaller.不动.mean() if len(smaller) else None,
                            smaller.减另一只.mean() if len(smaller) else None,
                            *bounds,
                        ]
                    )
                    if stamp == 0:
                        for s, group in rows.groupby("目标"):
                            assets.append(
                                [
                                    *descriptions,
                                    s,
                                    len(group),
                                    group.决策时间.str[:10].nunique(),
                                    group.相对价格.mean(),
                                    group.不动.mean(),
                                    group.减另一只.mean(),
                                    group.分散.mean(),
                                    group.全退.mean(),
                                ]
                            )
    files = dict(
        [
            save(
                "positions",
                "年 剔除LAB 小时 持仓 首小时 事件数 天数 合约数 价格差 比不动 比减另一只 比分散 比全退 不动中位数 胜不动 目标敞口 对照敞口 日等权比不动 日等权比另一只 日等权比分散 最大增量合约 除最大后比不动 除最大后比另一只 不动下限 不动上限 对照下限 对照上限 分散下限 分散上限 方向下限 方向上限",
                metrics,
            ),
            save(
                "contracts",
                "年 剔除LAB 小时 持仓 首小时 合约 次数 天数 价格差 比不动 比减另一只 比分散 比全退",
                assets,
            ),
        ]
    )
    frozen(
        HOME / "entry-ages.json",
        dict(
            study=digest(f),
            script=digest(Path(__file__)),
            files=files,
            note="发现首小时购买与亏损两个分组的结果不同后补做交叉检查。保留原活动条件、计划和主要评价。",
        ),
    )
    print(len(metrics), len(assets))
    print(
        [
            (r[3], r[5], round(r[9], 4), round(r[10], 4), round(r[18], 4))
            for r in metrics
            if not r[0] and r[2] == 6 and r[4] == "首小时亏损"
        ]
    )


if __name__ == "__main__":
    main()
