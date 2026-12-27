from __future__ import annotations
import sys
import math
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from sim.group_ledger import read, frozen
from sim.attribution import exit_value
from sim.regime_observation import digest
from continuous_advice import initialize, process, OPTIONS, DIR, BEGIN, END, FIRST, SOURCE, HOUR
from decision_clock import write_table, bjt

HOME = DIR / "snapshots"
NEAR = SOURCE.parent / "indicative"


def table(file):
    with file.open(encoding="utf-8-sig") as reader:
        return list(csv.DictReader(reader))


def market(t, refs):
    frames = []
    for folder in sorted(NEAR.glob("*")):
        if not folder.name.isdigit():
            continue
        stamp = int(folder.name)
        if not t * 1000 < stamp < (t + HOUR) * 1000:
            continue
        path = folder / "market.json"
        values = folder / "estimated.csv"
        book = read(path)
        refs[str(path)] = digest(path)
        refs[str(values)] = digest(values)
        expected = {
            r["账户"]: float(r["从启动起估算净收益"]) for r in table(values) if r["批次"] == "同一起点"
        }
        assert len(expected) == 18
        observed = [row["received"] for row in book.values()]
        assert max(observed) <= stamp and stamp - min(observed) < 20000
        assert all(-2000 <= row["received"] - row["E"] < 15000 for row in book.values())
        frames.append((stamp, book, expected))
    path = SOURCE / f"events/{t + HOUR}/before.json"
    refs[str(path)] = digest(path)
    frames.append(((t + HOUR) * 1000, read(path), None))
    return frames


def mark(state, quotes):
    value = []
    for name, pos in state["positions"].items():
        qty = pos["qty"]
        mid = cost = 0.0
        if abs(qty) > 1.0e-10:
            if name not in quotes:
                return None
            try:
                mid, cost = exit_value(qty, quotes, name, state["scenario"]["costs"])
            except ValueError as err:
                if "深度不足" in str(err):
                    return None
                raise
        value.append(pos["cash"] + mid - cost)
    return math.fsum(value)


def drawdown(track):
    peak = 10000.0 + track[0][1]
    start = track[0][0]
    largest = 0.0
    origin = low = start
    for when, pnl in track:
        if pnl is None:
            continue
        current = 10000.0 + pnl
        if current > peak:
            peak = current
            start = when
        drop = 100 * (1 - current / peak)
        if drop > largest:
            largest = drop
            origin, low = start, when
    return largest, origin, low


def summary(trace, a, b, title):
    out = []
    for (uid, version), rows in trace.items():
        here = [(t, pnl) for t, pnl in rows if a * 1000 <= t <= b * 1000]
        endpoints = [(t, pnl) for t, pnl in here if t % (HOUR * 1000) == 0]
        assert len(endpoints) == (b - a) // HOUR + 1
        official = drawdown(endpoints)
        actual = drawdown(here)
        assert actual[0] + 1.0e-8 >= official[0]
        early = here[0][1]
        observed = [(t, v - early) for t, v in here if v is not None]
        adverse = min(observed, key=lambda z: z[1])
        best = max(observed, key=lambda z: z[1])
        net = observed[-1][1]
        timing = next((u for u, v in observed if v > 1.0e-7), None)
        signal = next((u for u, v in observed if v < -1.0e-7), None)
        out.append(
            [
                uid,
                version,
                title,
                a,
                b,
                len(here) - 1,
                len(here) - len(observed),
                net,
                net * HOUR / (b - a),
                official[0],
                actual[0],
                actual[0] - official[0],
                actual[1],
                actual[2],
                adverse[1],
                adverse[0],
                best[1],
                best[0],
                timing,
                signal,
            ]
        )
    return out


def calculate(stop):
    anchor = DIR / str(stop)
    index = anchor / "verified.json"
    data = read(index)
    assert data["through"] == stop and data["variants"] == 5 and data["instruments"] == 18
    assert all(digest(anchor / k) == v for k, v in data["tables"].items())
    events = table(anchor / "events.csv")
    accounts = table(anchor / "accounts.csv")
    records = {(r["策略"], int(r["版本"]), r["起点北京时间"]): float(r["净收益"]) for r in events}
    assert len(records) == len(events) == data["rows"]
    refs = {str(index): digest(index)}
    lines = []
    checkpoints = []
    spreads = []
    ticks = []
    with TemporaryDirectory() as place:
        branches = initialize(Path(place))
        positions = {key: [(BEGIN * 1000, 0.0)] for key in branches}
        for t in range(BEGIN, stop, HOUR):
            process(branches, t, refs)
            frames = market(t, refs)
            signatures = [
                t,
                len(frames) - 1,
                *[
                    sum(
                        t * 1000 + low * 60000 <= s < t * 1000 + high * 60000
                        for s, q, baseline in frames[:-1]
                    )
                    for low, high in ((0, 25), (25, 40), (40, 60))
                ],
            ]
            assert sum(signatures[2:]) == signatures[1]
            ticks.append(signatures)
            for key, branch in branches.items():
                uid, version = key
                state = branch.state
                old = math.fsum(state["mark"]["nav"].values())
                assert abs(old - positions[key][-1][1]) < 1.0e-6
                last = max((r["ts"] for r in state["trades"]), default=0)
                one = []
                for n, (stamp, quotes, expected) in enumerate(frames):
                    assert last <= stamp
                    observed = mark(state, quotes)
                    if expected is not None and version == 0:
                        assert observed is not None and abs(observed - expected[uid]) < 1.0e-6
                    value = observed - old if observed is not None else None
                    stage = "整点" if expected is None else "期中"
                    positions[key].append((stamp, observed))
                    lines.append([uid, version, t, stamp, stage, (stamp / 1000 - t) / 60, observed, value])
                    one.append((stamp, value))
                end = one[-1][1]
                assert end is not None and abs(end - records[uid, version, bjt(t)]) < 1.0e-6
                valid = [(s, v) for s, v in one if v is not None]
                first = next((v for s, v in valid[:-1] if abs(v) > 1.0e-7), None)
                cross = next((s for s, v in valid if first is not None and first * v < -1e-10), None)
                low = min([v for s, v in valid] + [0.0])
                high = max([v for s, v in valid] + [0.0])
                warning = branch.events[-1]["action"]
                checkpoints.append(
                    [
                        uid,
                        version,
                        t,
                        warning,
                        len(valid) - 1,
                        first,
                        end,
                        low,
                        high,
                        cross,
                        int(first * end < -1.0e-10) if first is not None else None,
                    ]
                )
    ranges = [(BEGIN, stop, "整个区间")]
    if stop > FIRST:
        ranges.extend([(BEGIN, FIRST, "历史重演"), (FIRST, stop, "事前封存")])
    for a, b, title in ranges:
        aggregated = summary(positions, a, b, title)
        for row in aggregated:
            ref = next(
                r
                for r in accounts
                if (r["策略"], int(r["版本"]), r["起点北京时间"], r["终点北京时间"])
                == (row[0], row[1], bjt(a), bjt(b))
            )
            assert abs(float(ref["净收益"]) - row[7]) < 1.0e-6
            assert abs(float(ref["最大回撤"]) - row[9]) < 1.0e-6
        spreads += aggregated
    assert len(spreads) == 90 * len(ranges) and len(checkpoints) == len(events)
    assert len(lines) == 90 * sum(x[1] + 1 for x in ticks)
    return refs, lines, checkpoints, spreads, ticks


def main(t):
    assert BEGIN < t <= END and t % HOUR == 0
    refs, lines, checkpoints, spreads, ticks = calculate(t)
    dest = HOME / str(t)
    dest.mkdir(parents=True, exist_ok=True)
    files = dict(
        [
            write_table(dest, k, h, v)
            for k, h, v in [
                ("marks", "策略 版本 时段起点秒 估值时刻毫秒 类型 经过分钟 累计净收益 时段内净收益", lines),
                (
                    "intrahour",
                    "策略 版本 起点秒 动作 期中观测次数 首次非零期中损益 整小时净收益 最低累计 最高累计 首次反向毫秒 期中和末值异号",
                    checkpoints,
                ),
                (
                    "summary",
                    "策略 版本 区段 起点秒 截止秒 观测数 估值缺口数 净收益 每小时 整点回撤 观测回撤 回撤增量 观测高点毫秒 回撤低点毫秒 最低累计 最低时刻毫秒 最高累计 最高时刻毫秒 首次正值毫秒 首次负值毫秒",
                    spreads,
                ),
                ("coverage", "时段起点秒 整点外观测次数 前25分钟 25到40分钟 40分钟以后", ticks),
            ]
        ]
    )
    same = [r for r in spreads if r[1] == 0 and r[2] == "整个区间"]
    flip = [r for r in checkpoints if r[1] == 0 and r[10]]
    gaps = sum(r[6] is None for r in lines)
    frozen(
        dest / "verified.json",
        dict(
            through=t,
            inputs=refs,
            tables=files,
            program=digest(Path(__file__)),
            methods=OPTIONS,
            count=len(lines),
            gaps=gaps,
            opposite=len(flip),
            note="回撤根据已拍摄的盘口和整点估值核算。每个小时保留实际采样时刻，未插值。",
        ),
    )
    print(len(lines), len(flip), len({r[2] for r in flip}), gaps, len(ticks))
    print(
        [
            (r[0], round(r[9], 4), round(r[10], 4), round(r[11], 4))
            for r in sorted(same, key=lambda r: -r[11])[:5]
        ]
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
