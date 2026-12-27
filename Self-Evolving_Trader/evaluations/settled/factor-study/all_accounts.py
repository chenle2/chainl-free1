from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sim.attribution import compare
from sim.basket import timestamp, utc
from sim.group_ledger import read
from sim.live_table import aggregate, write
from sim.reconcile import recompute

BASE = Path("evaluations/live")
CONFIRM = BASE / "confirmation"


def joint(tag, market):
    source = market if market else BASE / "evidence" / tag
    aligned = source / "synchronized" if market else BASE / "aligned/evidence" / tag
    groups = {
        "原账户": source,
        "同步模拟": aligned,
        "占比对照": BASE / "adaptive",
        "分批对照": BASE / "staggered",
        "相对收益对照": BASE / "relative",
        "入选复核": CONFIRM,
        "持仓差异": BASE / "disparity",
        "账户比例对照": BASE / "participation",
    }
    with (BASE / "all-clock.csv").open(encoding="utf-8-sig") as f:
        fields, *raw = list(csv.reader(f))
    names = {(r[0], r[2]): r[1] for r in raw}
    assert len(names) == len(raw) == 71
    with (CONFIRM / "compare.csv").open(encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            names["入选复核", row[0]] = row[1] + " · " + row[2]
    assert len(names) == 75
    with (BASE / "disparity" / "compare.csv").open(encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            names["持仓差异", row[0]] = "大户持仓与账户比 · " + row[1] + " 小时"
    assert len(names) == 78
    with (BASE / "participation/compare.csv").open(encoding="utf-8-sig") as f:
        for r in list(csv.reader(f))[1:]:
            names["账户比例对照", r[0]] = r[1] + (" · 保留原持仓优先" if float(r[2]) else " · 原版")
    assert len(names) == 82
    start = read(CONFIRM / "trial.json")["start"]
    assert start == read(BASE / "disparity" / "trial.json")["start"]
    end = timestamp(raw[0][4])
    assert end <= read(CONFIRM / "status.json")["through"] and end >= start
    start = read(BASE / "participation/trial.json")["start"]
    assert start == 1798297200 and end <= read(BASE / "participation/status.json")["through"]
    if start >= end:
        print("entry waiting", flush=True)
        return
    count = (end - start) // 3600
    rows = []
    for batch, root in groups.items():
        nameset = sorted(p.parent.name for p in root.glob("*/paper.json"))
        costs, _ = compare(root, nameset, start, end)
        for key, *entry in costs:
            account = recompute(root, key)
            assert (
                account["valid"] + 2 * len(account.get("combined", ())) == account["completed"]
                and not account["invalid"]
            )
            index = (start - timestamp(account["first"])) // 3600
            assert index >= 0
            pnl = account["hourly_net"][index : index + count]
            assert len(pnl) == count
            total, rate, dd = aggregate(10000.0, pnl)
            assert abs(total - entry[11]) < 1e-6 and abs(rate - entry[12]) < 1e-6
            values = [
                batch,
                names[batch, key],
                key,
                utc(start),
                utc(end),
                count,
                rate,
                total,
                dd,
                entry[3],
                entry[8],
                entry[9],
                entry[10],
                entry[4],
                entry[6],
            ]
            rows.append([round(v, 8) if isinstance(v, float) else v for v in values])
    rows.sort(key=lambda r: (-r[6], r[0], r[2]))
    assert len(rows) == 82 and len(set((v[0], v[2]) for v in rows)) == 82
    write(BASE / "all-82.csv", fields, rows)
    print(
        count,
        len(rows),
        sum(row[6] > 0 for row in rows),
        round(sum(r[6] for r in rows) / len(rows), 6),
        rows[0][:2],
        rows[0][6],
    )
    for row in rows:
        if row[0] == "账户比例对照":
            print(row[1], row[6], row[7], row[8], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--state", type=Path)
    args = cli.parse_args()
    joint(args.tag, args.state)
