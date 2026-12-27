from __future__ import annotations
from pathlib import Path
import csv, sys
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.basket import utc, timestamp
from sim.ridge_signal import protected
from sim.portfolio_policy import apply_policy
from sim.neutral_share import allocation as contribution
from sim.relative_share import allocation
from sim.directional import hold
from signal_recovery import regenerate, derive
from neutral_complete import NAMES
from decision_trace_full import HOME, STORAGE


def cases():
    output = []
    group = NAMES[1].removeprefix("confirm-")
    _, _, markets, begin, _, _ = regenerate(2025, False, group, 0, "expanded")
    folder = STORAGE / "expanded-2025-0"
    meta = read(HOME / "expanded-2025-0.json")
    targets = [
        ("WIFUSDT", "2025-01-28T23:00:00Z", 5),
        ("WIFUSDT", "2025-02-02T21:00:00Z", 3),
        ("WIFUSDT", "2025-10-10T16:00:00Z", 4),
        ("SUIUSDT", "2025-11-20T13:00:00Z", 1),
        ("SUIUSDT", "2025-11-20T12:00:00Z", 0),
        ("AVAXUSDT", "2025-11-03T10:00:00Z", 4),
    ]
    for name, stamp, phase in targets:
        mo = next(m for m in markets if utc(m.start)[:7] == stamp[:7])
        p = mo.view.panel
        model = mo.models[group]
        rule = model["spec"]["members"][0]
        lag = model["lag_hours"]
        first = mo.initial + phase
        k = (timestamp(stamp) - mo.start) // 3600
        assert (k - phase) % 6 == 0
        idx = mo.initial + k - 1 - lag
        j = p.symbols.index(name)
        portfolios, _ = derive(mo.view, True)
        np.testing.assert_array_equal(portfolios[0], mo.neutral[group])
        for stage, z in [(0, portfolios[0]), (3, portfolios[2])]:
            initial = protected(mo.inputs, first, lag, rule)
            args = (p, initial, rule["stride"], first, lag, model, mo.previous[group], mo.alternative[group])
            x, interval, event, weak, restrict, _ = apply_policy(*args, z)
            exposure, share, score, _ = contribution(p, z, first, lag, model["neutral"])
            q, s, rel, which = allocation(mo.view, x, interval, first, lag, model, mo.inputs, z)
            alt = hold(z, first, lag, model["neutral"]["stride"])
            path = folder / f"{stage}-{phase}-0.npz"
            assert digest(path) == meta["paths"][path.name]
            with np.load(path, allow_pickle=False) as f:
                check = f[stamp[:7]][k, j]
                assert abs(check[6] - q[idx, j]) < 1.0e-10
            periods = [float(z[idx - d, j]) for d in range(0, 48, 6)]
            output.append(
                [
                    name,
                    stamp,
                    phase,
                    stage,
                    z[idx, j],
                    *periods,
                    share[idx, 0],
                    exposure[idx, j],
                    x[idx, j],
                    float(rel[idx]),
                    float(alt[idx, j]),
                    int(which[idx]),
                    int(restrict[idx, j]),
                    q[idx, j],
                    check[7],
                    check[1],
                ]
            )
            print(
                name,
                stamp,
                stage,
                np.round(
                    [
                        z[idx, j],
                        share[idx, 0],
                        exposure[idx, j],
                        x[idx, j],
                        rel[idx],
                        alt[idx, j],
                        which[idx],
                        q[idx, j],
                    ],
                    4,
                ).tolist(),
                flush=True,
            )
    file = HOME / "2025-selected-actions.csv"
    write_csv(
        file,
        [
            "合约",
            "时间",
            "启动",
            "持仓版",
            "当期多空分量",
            *[f"前{k}小时" for k in range(0, 48, 6)],
            "多空均权",
            "分批后贡献",
            "主组合权重",
            "相对策略占比",
            "相对多空目标",
            "改用空头",
            "受限",
            "最终目标",
            "取整目标",
            "零延迟成交后",
        ],
        output,
    )
    frozen(
        file.with_suffix(".json"), dict(receipts=digest(HOME / "expanded-2025-0.json"), output=digest(file))
    )


if __name__ == "__main__":
    cases()
