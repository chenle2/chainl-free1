from route_training import series, STORE, HOME, CASES, GROUPS, check
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
import numpy as np
from pathlib import Path

check()
evidence = {}
rows = []
groups = []
for y, o in CASES[1:]:
    s = series(y, o)
    fn = STORE / f"{y}-{o}.npz"
    info = read(fn.with_suffix(".json"))
    assert info["values"] == digest(fn)
    evidence[fn.name] = info["values"]
    with np.load(fn, allow_pickle=False) as f:
        scores = f["scores"]
        choices = f["actions"][:, 1]
        margins = f["margin"][:, 1]
    cost = 9.8 * abs(s["targets"] - s["targets"][:, :1]).sum(2)
    complete = s["whole"]
    realized = s["signal"]
    chosen = np.flatnonzero(complete & (choices != 0))
    chosen_n = choices[chosen]
    assert np.all(s["seen"][chosen, chosen_n])
    assert np.max(abs(margins[chosen] + cost[chosen, chosen_n] - scores[chosen, 2, chosen_n])) < 1e-7
    for scope in ("全部", "实际转入"):
        for j, name in enumerate(GROUPS[1:], 1):
            active = complete & s["seen"][:, j]
            if scope == "实际转入":
                active &= choices == j
            positive = realized[active, j]
            value = scores[active, 2, j]
            friction = cost[active, j]
            assert len(value) > 1
            rows.append(
                [
                    y,
                    o,
                    scope,
                    name,
                    len(value),
                    value.mean(),
                    positive.mean(),
                    friction.mean(),
                    (value > positive).mean(),
                    (positive > 0).mean(),
                    (positive > friction).mean(),
                    np.corrcoef(value, positive)[0, 1],
                    np.mean(abs(value - positive)),
                    np.mean(abs(positive)),
                    np.mean(positive - value),
                ]
            )
    for scope, lo, hi in [
        ("全部", 0, 1.0e9),
        ("小于5", 0, 5),
        ("5至15", 5, 15),
        ("15至30", 15, 30),
        ("至少30", 30, 1.0e9),
    ]:
        sel = chosen[(margins[chosen] >= lo) & (margins[chosen] < hi)]
        if not len(sel):
            continue
        indices = choices[sel]
        obs = realized[sel, indices]
        paid = cost[sel, indices]
        expected = scores[sel, 2, indices]
        groups.append(
            [
                y,
                o,
                scope,
                len(sel),
                expected.mean(),
                obs.mean(),
                paid.mean(),
                np.median(obs),
                np.mean(obs > 0),
                np.mean(obs > paid),
                np.mean(expected - obs),
                np.mean(obs - paid),
            ]
        )
    print(
        y,
        o,
        len(chosen),
        np.round(
            [realized[chosen, chosen_n].mean(), cost[chosen, chosen_n].mean(), margins[chosen].mean()], 3
        ),
    )
files = {}
for f, columns, table in [
    (
        "estimates",
        "年 剔除LAB 范围 备选 样本 预测增量 观察增量 门槛 预测偏高比例 观察值为正比例 超过门槛比例 相关系数 绝对误差 零预测误差 偏差",
        rows,
    ),
    (
        "advantage",
        "年 剔除LAB 预测扣门槛组 样本 预测增量 观察增量 门槛 中位数 观察值为正比例 观察值超过门槛比例 预测高出 扣门槛后观察值",
        groups,
    ),
]:
    assert all(len(r) == len(columns.split()) for r in table)
    out = HOME / (f + ".csv")
    write(
        out,
        columns.split(),
        [
            [(round(float(v), 8) or 0.0) if isinstance(v, (float, np.floating)) else v for v in r]
            for r in table
        ],
    )
    files[out.name] = digest(out)
frozen(
    HOME / "calibration.json",
    dict(
        program=digest(Path(__file__)),
        files=files,
        sources=evidence,
        unit="每次按一万本金考察随后六小时的独立模拟组合净收益差，扣门槛只用于预测诊断。",
    ),
)
