from __future__ import annotations
from pathlib import Path
import numpy as np
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from entry_filter import candidate, select_month, FlowHistory
from sim.position_overlay import PositionInputs
from pressure_flow_gate import signal, CACHED
from pressure_spreads import tables
from pressure_audit import HOME, CASES
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv

DEST = HOME / "contract-inference"


def compute(y, o):
    signal((y, o))
    src, candidates, _ = CACHED[y, o]
    cash = tables(src)[2]
    outcome = []

    def run(a, b, i):
        count = b - a
        rows = src.series[i]
        steps = src.clock[a:b]
        axis = np.arange(steps[0] - 960 * 3600, steps[-1] - 3600, 3600)
        records = rows[958 : 958 + count]
        known = rows[790 : 958 + count]
        data = PositionInputs(
            steps,
            src.targets[a:b, 0],
            axis,
            rows[: 958 + count, :, 3],
            rows[: 958 + count, :, 8] > 0,
            records[:, :, 12],
            records[:, :, 11],
            records[:, :, 13],
        )
        spot = cash[i, : 168 + count]
        volumes = FlowHistory(
            axis[-168 - count :], known[:, :, 4], known[:, :, 5], spot[:, :, 4], spot[:, :, 5]
        )
        return select_month(data, volumes, candidate())

    for i, (a, b) in enumerate(src.spans):
        result = run(a, b, i)
        diff = abs(result.targets - candidates[41, a:b])
        if diff.max() > 1.0e-8:
            row, col = np.unravel_index(np.argmax(diff), diff.shape)
            print(
                y,
                o,
                i,
                row,
                col,
                diff.max(),
                result.targets[row, col],
                candidates[41, a + row, col],
                result.without_filter[row, col],
                result.pressure_warning[row, col],
                result.position_warning[row, col],
                flush=True,
            )
            raise ValueError("与历史版本存在差异")
        check = run(a, a + 317, i)
        np.testing.assert_allclose(check.targets, result.targets[:317], atol=1.0e-10, rtol=0.0)
        visible = np.isfinite(result.spot_flow)
        outcome.append(
            [
                y,
                o,
                i + 1,
                len(result.targets),
                int(visible.sum()),
                int((result.first & result.position_warning).sum()),
                int((result.first & result.pressure_warning).sum()),
                int(result.blocked.sum()),
                float(diff.max()),
            ]
        )
    return outcome


def main():
    records = []
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        for task in as_completed([pool.submit(compute, *case) for case in CASES]):
            records.extend(task.result())
    assert len(records) == 60
    DEST.mkdir(exist_ok=True, parents=True)
    f = DEST / "weights.csv"
    write_csv(
        f, "年 递补 月份 小时 现货可用 首次持仓冲突 首次量差冲突 跳过数 最大偏差".split(), sorted(records)
    )
    source = read(HOME / "flows-24/evidence.json")
    frozen(
        DEST / "checked.json",
        dict(
            test=digest(Path(__file__)),
            source=source["code"],
            installed=digest(Path(__file__).with_name("entry_filter.py")),
            records=len(records),
            table=digest(f),
        ),
    )
    print(len(records), sum(r[3] for r in records), max(r[-1] for r in records))


if __name__ == "__main__":
    main()
