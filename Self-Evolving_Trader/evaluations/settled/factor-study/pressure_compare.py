from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import csv
import numpy as np
from position_overlay import allocate, PositionInputs, WeightPolicy
from pressure_flow import settled
from pressure_inputs import load_data
from pressure_engine import run_year
from pressure_audit import HOME, CASES
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest

POLICY = WeightPolicy(6, 0.5, 0.25, 0.5, 3.0, 6, 24, 0.12, 0.2, 0.5)
STORE = {}
ORIGIN = HOME / "flow-09"


def make(raw, times, w):
    count = len(w)
    window = raw[: 958 + count]
    end = window[958:]
    data = PositionInputs(
        times,
        w,
        np.arange(times[0] - 960 * 3600, times[-1] - 3600, 3600),
        window[:, :, 3],
        window[:, :, 8] > 0,
        end[:, :, 12],
        end[:, :, 11],
        end[:, :, 13],
    )
    target = allocate(data, POLICY)
    return np.stack((target.original, target.trend, target.reduced, target.positioning))


def check(key):
    year, omit = key
    data = load_data(year, omit, True)
    pieces = []
    records = []
    for i, (a, b) in enumerate(data.spans):
        series = data.series[i]
        w = data.targets[a:b, 0]
        expected = settled(w, series)
        actual = make(series, data.clock[a:b], w)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
        sample = []
        for n in (1, 6, 139, 359, len(w)):
            point = max(0, n - 6)
            view = make(series[point : 958 + n], data.clock[a + point : a + n], w[point:n])
            gap = abs(view[:, -1] - actual[:, n - 1]).max()
            sample.append(gap)
            assert gap < 1.0e-8, (n, gap)
        pieces.append(actual)
        records.append([year, omit, i + 1, len(w), abs(actual - expected).max(), max(sample)])
    values = np.concatenate(pieces, axis=1)
    proof = read(ORIGIN / "receipts.json")
    runs = []
    for phase in range(6):
        folder = ORIGIN / f"{year}-{omit}-{phase}"
        assert digest(folder / "verified.json") == proof["receipts"][folder.name]
        source = read(folder / "verified.json")
        with (folder / "accounts.csv").open(encoding="utf-8-sig") as f:
            ref = list(csv.DictReader(f))
        assert all(digest(folder / p) == source["files"][p] for p in ["hourly.npz", "accounts.csv"])
        with np.load(folder / "hourly.npz", allow_pickle=False) as z:
            net = z["net"]
        for j, row in enumerate(ref):
            idx = int(row["版本"])
            if idx > 3:
                continue
            wealth = int(row["复投"])
            lag = int(row["延迟"])
            spec = [10000.0, 10000.0, wealth, 7.5, 2.0, 4.0, 0.05, [0.005, 0.02, 0.02, 0.01][idx]]
            cadence = np.arange(len(data.clock)) % 6 == phase
            metrics, gain, _, _ = run_year(data, values[idx], cadence, lag, spec, False)
            np.testing.assert_allclose(gain, net[j], rtol=0.0, atol=1.0e-6)
            assert int(row["成交数"]) == metrics[10]
            runs.append(
                [
                    year,
                    omit,
                    idx,
                    phase,
                    lag,
                    wealth,
                    len(gain),
                    metrics[10],
                    abs(gain - net[j]).max(),
                    abs(float(row["交易成本"]) - metrics[7]),
                ]
            )
    return records, runs


def main():
    controls = []
    paths = []
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        for fut in as_completed([pool.submit(check, key) for key in CASES]):
            rows, checkpoints = fut.result()
            controls.extend(rows)
            paths.extend(checkpoints)
    assert len(controls) == 60 and len(paths) == 480
    dest = HOME / "inference"
    dest.mkdir(exist_ok=True, parents=True)
    files = {}
    for label, cols, records in [
        ("signals", "年 递补 月份 小时 全月权重误差 滚动权重误差", controls),
        ("comparison", "年 递补 版本 起点 延迟 复投 小时 成交 逐时净收益偏差 成本差", paths),
    ]:
        file = dest / (label + ".csv")
        write_csv(file, cols.split(), sorted(records))
        files[file.name] = digest(file)
    frozen(
        dest / "validation.json",
        dict(
            method=digest(Path(__file__)),
            model=digest(Path(__file__).with_name("position_overlay.py")),
            reference=digest(ORIGIN / "receipts.json"),
            files=files,
            parameters=vars(POLICY),
        ),
    )
    print(
        len(controls),
        len(paths),
        sum(r[6] for r in paths),
        np.max(np.array(controls)[:, -2:], 0),
        np.max(np.array(paths)[:, -2:], 0),
    )


if __name__ == "__main__":
    main()
