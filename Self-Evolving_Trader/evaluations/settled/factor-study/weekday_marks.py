from __future__ import annotations

import numpy as np
from weekday_check import FOLDER, FEES, sample_month, utc, timestamp, month_edges, write_csv
from weekday_protection import CHOICES, allocations, execute
from sim.mark_risk import minute_path, mark_path
from iteration_study import MARKPATH


CHECKS = (
    ("2026-04-17", 10),
    ("2026-04-17", 47),
    ("2026-06-05", 2),
    ("2026-06-19", 2),
    ("2026-07-08", 24),
    ("2026-07-09", 24),
    ("2026-07-10", 24),
    ("2026-07-11", 24),
)


def run(day, phase):
    start = timestamp(day)
    first = timestamp(day[:7] + "-01")
    end = month_edges(first, first + 40 * 86400)[0][1]
    month, book, raw = sample_month((first, end))
    image = MARKPATH if day.startswith("2026-07") else FOLDER / "marks"
    ref = book.view.panel
    marks = minute_path(image, ref, start, start + 86400)
    offset = book.initial + phase
    dates = ref.time[offset:]
    valid = (dates >= start) & (dates < start + 86400)
    when = (dates[::48] // 86400 + 3) % 7
    rows = []
    for name, weak in zip(("自身记录", "共同记录"), CHOICES[month, phase]):
        for method, weights, active, count in allocations(raw, book, offset, 1, when, weak):
            metrics, curve, capital = execute(book, weights, offset, 1, active, 10000.0, FEES[0], 10000.0)
            assert metrics[6] < 0.0
            t, nav, low, stress = mark_path(capital, dates, start, marks, 0.01)
            at = np.argmax(1.0 - nav / np.maximum.accumulate(nav))
            peak = int(np.argmax(nav[: at + 1]))
            bottom = int(np.argmin(nav))
            prices = marks[:, :, 2]
            position = np.repeat(capital[valid, 2:], 60, axis=0)
            exposure = (np.abs(position) * prices).sum(1)
            idx = np.argmax(exposure / np.maximum(1.0e-9, nav))
            strongest = int(np.argmax(abs(position[idx]) * prices[idx]))
            rows.append(
                [
                    day,
                    phase,
                    name,
                    method,
                    weak + 1,
                    utc(t[peak]),
                    utc(t[at]),
                    nav[peak],
                    nav[at],
                    100.0 * (1.0 - nav[at] / nav[peak]),
                    nav[bottom],
                    low.min(),
                    stress.min(),
                    exposure[idx] / nav[idx],
                    utc(t[idx]),
                    ref.symbols[strongest],
                    position[idx, strongest],
                    prices[idx, strongest],
                    metrics[0],
                    metrics[1] * 100,
                ]
            )
    return rows


if __name__ == "__main__":
    out = sum([run(day, slot) for day, slot in CHECKS], [])
    write_csv(
        FOLDER / "stress-days.csv",
        [
            "日期 UTC",
            "相位",
            "筛选方法",
            "操作",
            "弱星期",
            "当日峰值时间",
            "当日谷底时间",
            "峰值净值",
            "谷底净值",
            "分钟回撤%",
            "日内最低净值",
            "分钟不利价格估值下界",
            "假设保留1%维持保证金的最低差额",
            "最高名义敞口比",
            "最高敞口时间",
            "最高敞口时最大合约",
            "数量",
            "标记价格",
            "月净收益",
            "月内整点回撤%",
        ],
        out,
    )
    print(len(out), min(r[10] for r in out), min(r[11] for r in out), min(r[12] for r in out))
