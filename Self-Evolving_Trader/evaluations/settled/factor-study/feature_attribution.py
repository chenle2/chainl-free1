from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from rank_features import inputs
from sim.net_rate import weights
from weekday_drivers import plan
from weekday_check import FOLDER, utc, timestamp, month_edges, sample_month, write_csv
from weekday_protection import CHOICES


def details(dates):
    tag, mo, standard = sample_month(dates)
    market = mo.view.panel
    rules = {
        (item, x): weights(score, 1, "both", 2)
        for item, x, score in inputs(mo.view, mo.initial)
        if (item, x) in (("大户相对全体", 0.25), ("流动性支持", 0.5))
    }
    days = []
    legs = []
    switches = []
    for shift in range(48):
        begin = mo.initial + shift
        stamps = market.time[begin::48]
        avoid = (stamps // 86400 + 3) % 7 == CHOICES[tag, shift][1]
        avoid[0] = False
        old, account = plan(mo, begin, standard, avoid)
        for (rule, intensity), candidate in rules.items():
            score, held = plan(mo, begin, candidate, avoid)
            effect = held - account
            change = score - old
            edge = effect.sum(axis=0)
            for j, coin in enumerate(market.symbols):
                legs.append([tag, shift, rule, coin, *edge[j, :4].tolist(), abs(effect[:, j, 4]).sum()])
            points = np.r_[np.zeros(shift), change].reshape(-1, 24).sum(axis=1)
            for j, value in enumerate(points):
                days.append([tag, shift, rule, utc(mo.start + j * 86400)[:10], value])
            for i, stamp in enumerate(stamps):
                if avoid[i]:
                    continue
                t = begin - 2 + i * 48
                if np.array_equal(standard[t], candidate[t]):
                    continue
                left = i * 48
                following = np.flatnonzero(~avoid[i + 1 :])
                right = (
                    min(len(change), left + (int(following[0]) + 1) * 48) if len(following) else len(change)
                )
                new_names = [
                    f"{market.symbols[k]}({candidate[t, k]:+.2f})"
                    for k in np.flatnonzero((candidate[t] != standard[t]) & (candidate[t] != 0))
                ]
                dropped = [
                    f"{market.symbols[k]}({standard[t, k]:+.2f})"
                    for k in np.flatnonzero((candidate[t] != standard[t]) & (standard[t] != 0))
                ]
                switches.append(
                    [
                        tag,
                        shift,
                        rule,
                        utc(stamp),
                        right - left,
                        "、".join(dropped),
                        "、".join(new_names),
                        change[left:right].sum(),
                        effect[left:right, :, 1].sum(),
                        effect[left:right, :, 2].sum(),
                        effect[left:right, :, 3].sum(),
                    ]
                )
    return legs, days, switches


if __name__ == "__main__":
    dates = month_edges(timestamp("2023-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(details, dates))
    legs, days, switches = [sum((r[j] for r in result), []) for j in range(3)]
    keys = ["月份", "时点", "因素"]
    write_csv(
        FOLDER / "rank-coins.csv",
        [*keys, "合约", "总影响", "价格增量", "资金费节省", "交易成本节省", "仓位差异绝对值和"],
        legs,
    )
    write_csv(FOLDER / "rank-days.csv", [*keys, "日期UTC", "增量"], days)
    write_csv(
        FOLDER / "rank-events.csv",
        [
            *keys,
            "触发UTC",
            "持有小时",
            "原目标",
            "调整目标",
            "总增量",
            "价格增量",
            "资金费节省",
            "交易成本节省",
        ],
        switches,
    )
    print(len(legs), len(days), len(switches))
