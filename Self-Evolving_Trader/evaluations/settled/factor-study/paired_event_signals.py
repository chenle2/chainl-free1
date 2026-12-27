from __future__ import annotations

import numpy as np
from sim.net_rate import weights
from sim.group_ledger import frozen, read
from weekday_check import sample_month, FOLDER, timestamp, utc, write_csv
from weekday_protection import CHOICES
from weekday_drivers import plan
from conflicting_inputs import choices


def compare(directory, market, signals):
    data = read(directory / "information.json")
    root = data["clock"]
    phase = data["phase"]
    frame = market.view.panel
    leg = frame.symbols.index(data["asset"])
    index = int(frame.time.searchsorted(root))
    first = market.initial + phase
    grid = frame.time[first::48]
    pauses = (grid // 86400 + 3) % 7 == CHOICES["2026-12", phase][1]
    pauses[0] = False
    left = index - first
    assert left % 48 == 0 and not pauses[left // 48]
    areas = []
    controls = []
    fixed = signals["仅动量与资金费"]
    comparison = signals["持仓相对全体"]
    baseline, account = plan(market, first, fixed, pauses)
    equity = 10000.0 + baseline[:left].sum()
    raw = index - 2
    assert frame.time[raw] + 3600 == data["until"]
    test = {k: v[raw].copy() for k, v in signals.items()}
    reduced = test["方向冲突停用"].copy()
    reduced[leg] *= 0.5
    test["方向冲突停用且该合约减半"] = reduced
    test["两组目标权重等分"] = (fixed[raw] + comparison[raw]) / 2.0
    test["本轮不调仓"] = fixed[raw]
    for rule, row in test.items():
        mask = pauses.copy()
        control = fixed.copy()
        control[raw] = row
        if rule == "本轮不调仓":
            mask[left // 48] = True
        net, book = plan(market, first, control, mask)
        np.testing.assert_array_equal(net[:left], baseline[:left])
        np.testing.assert_array_equal(book[:left], account[:left])
        for span in (1, 6, 24, 48):
            cut = slice(left, left + span)
            path = equity + np.r_[0.0, net[cut].cumsum()]
            decline = max(1.0 - path / np.maximum.accumulate(path))
            result = dict(
                rule=rule,
                span=span,
                nav=float(equity),
                allocation=float(row[leg]),
                prior=float(account[left, leg, 5]),
                gross=float(abs(book[left, :, 6]).sum()),
                position=float(book[left, leg, 6]),
                net=float(net[cut].sum()),
                effect=float(net[cut].sum() - baseline[cut].sum()),
                driver=float(book[cut, leg, 0].sum()),
                price=float(book[cut, leg, 1].sum()),
                carry=float(book[cut, leg, 2].sum()),
                fees=float(book[cut, leg, 3].sum()),
                drawdown=float(decline),
            )
            areas.append(result)
            controls.append([utc(root), phase, *result.values()])
            assert abs(result["driver"] - result["price"] - result["carry"] - result["fees"]) < 1.0e-6
    frozen(directory / "paired.json", dict(clock=root, signals_until=data["until"], window=48, results=areas))
    return controls


if __name__ == "__main__":
    label, mo, original = sample_month((timestamp("2026-12-01"), timestamp("2026-12-25")))
    methods = {
        k: weights(v, 1, "both", 2)
        for k, v in choices(mo.view)
        if k in ("仅动量与资金费", "持仓相对全体", "方向冲突停用", "分数最多变化一半")
    }
    np.testing.assert_array_equal(methods["仅动量与资金费"], original)
    rows = []
    for case in sorted((FOLDER / "cases").glob("1*")):
        rows += compare(case, mo, methods)
    write_csv(
        FOLDER / "paired-actions.csv",
        [
            "起点 UTC",
            "相位",
            "规则",
            "小时",
            "相同期初净值",
            "目标权重",
            "原持仓",
            "总持仓",
            "该合约名义金额",
            "净收益",
            "相对原方案",
            "该合约净收益",
            "价格变化",
            "资金费贡献",
            "执行贡献",
            "最大回撤",
        ],
        rows,
    )
    print(len(rows))
