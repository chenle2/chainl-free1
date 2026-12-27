from __future__ import annotations
from contextlib import closing
from pathlib import Path
import time
import math
import sys
import numpy as np
from sim.basket import readonly, utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.paper import liquidation
from sim.attribution import midpoint

ROOT = Path("evaluations/live")
DAY = ROOT / "pressure-prices"
A = ROOT / "pressure"
B = ROOT / "pressure-extension"
FIRST = 1798387200
LAST = 1798426800


def window(source, t):
    assert t % 3600 == 0 and FIRST <= t < LAST
    trial = read(B / "trial.json")
    marker = B / "events" / str(t)
    event = read(marker / "market.json")
    assert event == read(A / "events" / str(t) / "market.json")
    tape = {s: [] for s in trial["symbols"]}
    seen = []
    now = int(time.time() * 1000)
    latest = min(now, (t + 3600) * 1000)
    assert latest > (t + 110) * 1000
    with closing(readonly(source / "quotes.sqlite3")) as db:
        lines = db.execute(
            "SELECT ts,symbol,bid,ask,bid_qty,ask_qty,book_ms FROM quotes WHERE ts>=? AND ts<? ORDER BY ts,symbol",
            (t * 1000, latest),
        )
        for at, asset, bid, ask, bd, ad, origin in lines:
            if asset not in tape:
                continue
            if not seen or at != seen[-1]:
                seen.append(at)
            tape[asset].append([at, bid, ask, bd, ad, origin])
    return trial, tape, seen, event, latest


def record(source, t):
    manifest, snapshots, stamps, orders, last = window(source, t)
    assert len(stamps) > 0
    sealed = max(q["time"] for q in orders["entries"].values())
    index = {k: {r[0]: r for r in v} for k, v in snapshots.items()}
    chosen = []
    invalid = []
    records = []
    for when in stamps:
        if when <= sealed:
            continue
        group = {}
        for symbol, capture in index.items():
            if when not in capture:
                break
            row = capture[when]
            if row[-1] is None or not 0.0 < row[1] < row[2] or not (0 <= when - row[-1] <= 30000):
                break
            group[symbol] = row
        if len(group) < len(index):
            invalid.append(when)
            continue
        chosen.append(when)
        records.append(group)
    assert len(records) > 0
    through = last // 1000 // 3600
    current = t + 3600 if through * 3600 > t else t
    assert current >= t
    folder = DAY / str(t) / (str(t + 3600) if current > t else "sample-" + str(chosen[-1]))
    folder.mkdir(parents=True, exist_ok=True)
    symbols = manifest["symbols"]
    for home in (A, B):
        assert read(home / "status.json")["through"] == t
    blocked = "NEARUSDT"
    outcomes = []
    pairs = []
    gaps = np.diff(np.asarray([sealed, *chosen, last]))
    for home, profile, labels in [
        (A, "p", list(range(4))),
        (B, "s", [0, 1, 9, 10, 3, 33, 34, 45, 5, 57, 58, 59]),
    ]:
        sample = {}
        months = read(home / "trial.json")
        elapsed = (t - months["start"]) // 3600
        for label in labels:
            for phase in range(min(6, elapsed + 1)):
                key = ("s" if home == B else "v") + str(label) + "-r0-p" + str(phase)
                state = read(home / key / "paper.json")
                assert state["mark"]["time"] == t and not state["invalid"]
                initial = math.fsum(state["mark"]["nav"].values())
                costs = state["scenario"]["costs"]
                path = []
                usable = []
                for book in records:
                    parts = {}
                    complete = True
                    for symbol, e in state["positions"].items():
                        qty = e["qty"]
                        tick = book[symbol]
                        if qty > 0 and abs(qty) > tick[3] or qty < 0 and abs(qty) > tick[4]:
                            complete = False
                        parts[symbol] = liquidation(e, [None, tick[1], tick[2]], costs)
                    path.append(
                        [math.fsum(parts.values()) - initial, parts[blocked] - state["mark"]["nav"][blocked]]
                    )
                    usable.append(complete)
                path = np.asarray(path)
                sample[label, phase] = path
                outcomes.append(
                    [
                        key,
                        phase,
                        initial,
                        path[-1, 0],
                        path[:, 0].min(),
                        path[:, 0].max(),
                        int(sum(usable)),
                        len(usable),
                        path[-1, 1],
                        state["positions"][blocked]["qty"],
                    ]
                )
        if home == B:
            for j, k in ((33, 3), (33, 34), (9, 1), (57, 5)):
                for p in range(min(6, elapsed + 1)):
                    delta = sample[j, p] - sample[k, p]
                    pairs.append(
                        [
                            j,
                            k,
                            p,
                            delta[-1, 0],
                            delta[:, 0].min(),
                            delta[:, 0].max(),
                            delta[-1, 1],
                            delta[:, 1].min(),
                            delta[:, 1].max(),
                        ]
                    )
    outputs = {}
    for name, title, items in [
        (
            "accounts",
            "账户 起点 整点前净值变化 本小时变化 最低 最高 全量一档可平次数 观测数 NEAR贡献 NEAR数量",
            outcomes,
        ),
        ("pairs", "试验 对照 起点 小时差额 差额最低 差额最高 NEAR差额 NEAR最低 NEAR最高", pairs),
    ]:
        f = folder / (name + ".csv")
        write_csv(f, title.split(), items)
        outputs[f.name] = digest(f)
    tape = folder / "book.npz"
    book_array = np.asarray([[q[name] for name in symbols] for q in records])
    np.savez_compressed(tape, quotes=book_array, names=np.array(symbols))
    outputs[tape.name] = digest(tape)
    facts = dict(
        code=digest(Path(__file__)),
        start=t,
        last=chosen[-1],
        elapsed=last - t * 1000,
        terminal=current > t,
        observed=len(records),
        excluded=len(invalid),
        largest_interval=int(max(gaps)),
        received=sealed,
        manifest=digest(B / "trial.json"),
        files=outputs,
        label="按一档买卖价估算，超出一档数量和30秒报价缺口另行标识。时间序列不替代整点深度结算。",
    )
    frozen(folder / "report.json", facts)
    print(str(folder), facts["observed"], facts["excluded"], facts["largest_interval"])
    print(
        utc(chosen[-1] // 1000),
        [r for r in pairs if r[0] == 33 and r[2] == 0],
        midpoint(orders["before"][blocked]),
        np.mean(records[-1][blocked][1:3]),
    )


if __name__ == "__main__":
    record(Path(sys.argv[1]), int(sys.argv[2]))
