from collections import defaultdict
import re, csv, sys
import numpy as np
from sim.rate_audit import write_csv
from assemble import ROOT

DST = ROOT / "iteration/without-lab"


def load(name):
    out = defaultdict(dict)
    with (ROOT / (name + "-days.csv")).open(encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            key = tuple(row[:4])
            assert row[4] not in out[key]
            out[key][row[4]] = np.asarray(row[5:], float)
    assert len(out) == 144
    dates = sorted(next(iter(out.values())))
    assert len(dates) == 358
    return dates, {k: np.stack([entries[day] for day in dates]) for k, entries in out.items()}


def loss(values, dates):
    start = 10000.0
    curve = start + np.r_[0.0, values.cumsum()]
    path = 1 - curve / np.maximum.accumulate(curve)
    stop = path.argmax()
    top = curve[: stop + 1].argmax()
    return [
        path[stop],
        dates[top - 1] if top else "期初",
        dates[stop - 1] if stop else "期初",
        curve[stop] - curve[top],
    ]


def review(tag):
    assert re.fullmatch(r"yearless[0-9]+", tag)
    dates, ref = load("yentry-year6")
    timing, observed = load(tag)
    assert dates == timing and ref.keys() == observed.keys()
    calendar = np.array(dates)
    sections = (
        ("原名单", "2026-01-01", "2026-06-01"),
        ("首次替换", "2026-06-01", "2026-07-01"),
        ("继续替换", "2026-07-01", "2026-09-01"),
        ("恢复共同名单", "2026-09-01", "2026-12-25"),
    )
    results = []
    drawdowns = []
    for name, cap, lag in sorted({(a, b, d) for a, b, c, d in ref}):
        paths = []
        for block in (ref, observed):
            paths.append(np.stack([block[name, cap, str(i), lag] for i in range(6)]).mean(0))
        before, after = paths
        drawdowns.append([name, cap, lag, *loss(before[:, 0], dates), *loss(after[:, 0], dates)])
        total = 0.0
        for mode, left, right in sections:
            choice = (calendar >= left) & (calendar < right)
            old = before[choice]
            new = after[choice]
            if mode == "原名单":
                np.testing.assert_allclose(old, new, atol=1.0e-6, rtol=0.0)
            gross, scale, fees, funding = (new - old).sum(0)
            total += gross
            results.append(
                [
                    name,
                    cap,
                    lag,
                    mode,
                    left,
                    right,
                    len(old) * 24,
                    old[:, 0].sum(),
                    new[:, 0].sum(),
                    gross,
                    gross + fees + funding,
                    -fees,
                    -funding,
                    scale / len(old),
                ]
            )
        assert np.isclose(total, (after - before)[:, 0].sum())
    write_csv(
        DST / (tag + "-regimes.csv"),
        [
            "策略",
            "仓位",
            "延迟",
            "期间",
            "开始",
            "结束",
            "小时",
            "原收益",
            "重算收益",
            "变化",
            "价格影响",
            "成本影响",
            "资金费影响",
            "平均名义持仓变化",
        ],
        results,
    )
    write_csv(
        DST / (tag + "-troughs.csv"),
        [
            "策略",
            "仓位",
            "延迟",
            "原按日回撤",
            "原峰值日",
            "原低点日",
            "原损失",
            "重新选币后按日回撤",
            "峰值日",
            "低点日",
            "最大损失",
        ],
        drawdowns,
    )
    print(len(results), len(drawdowns))


if __name__ == "__main__":
    review(sys.argv[1])
