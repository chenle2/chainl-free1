from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory
from sim.paper import new_account
from sim.group_ledger import read, advance, frozen
from sim.basket import utc
from sim.regime_observation import digest
from sim.live_table import write
from sim.attribution import account
from capital_control import BOOK, collect, check, TRIAL
from minute_table import OUT

ROOT = BOOK.parent / "forward-desk" / "slow-clocks"
PLAN = "b69976b1876572d785739973faad89f1c4c2ff389fb05327dc30438d2e0c0187"
GROUPS = ("base-relative", "regime-half")


def plans(stamp):
    f = ROOT / f"plans-{stamp}.json"
    ack = ROOT / f"ack-{stamp}.json"
    source = BOOK / f"events/{stamp}/decision.json"
    data = read(f)
    prior = read(ack)
    assert digest(OUT / "intraday-clocks.json") == data["rule"] == PLAN
    assert digest(OUT.parents[1] / "observed_clocks.py") == data["code"]
    assert digest(source) == data["order"] and prior["receipt"] == digest(f)
    assert data["at"] == prior["at"] == stamp and data["issued"] <= prior["received"]
    if stamp > 1798336800:
        assert prior["received"] < 1000 * stamp
    signals = read(source)
    target = {}
    for uid in GROUPS:
        official = signals["targets"][uid]
        records = data["plans"][uid]
        assert len(records) == 12 and records[0]["weights"] == official["weights"]
        assert all(r["index"] == i and r["anchor"] == 1796263200 + i * 21600 for i, r in enumerate(records))
        average = {s: math.fsum(r["weights"][s] for r in records) / 12 for s in official["weights"]}
        assert (
            math.fsum(abs(v) for v in average.values()) <= 1.000001
            and max(abs(v) for v in average.values()) <= 0.250001
        )
        target[uid] = [r["weights"] for r in records] + [average]
    return target, dict(receipt=digest(ack), plan=digest(f))


def path(uid, slot, first, stop, events, meta, book):
    model = read(BOOK / uid / "model.json")
    state = new_account(model, meta["versions"][uid], first)
    shifts = []
    with TemporaryDirectory() as name:
        for t, (market, decision, charge, terminal) in events.items():
            if t < first:
                continue
            adjusted = None
            if decision is not None:
                official = decision["targets"][uid]
                assert official["reinvest"] and official["due"] == (t in book)
                target = official
                if official["due"]:
                    new = book[t][uid][slot]
                    difference = math.fsum(abs(new[k] - v) for k, v in official["weights"].items())
                    shifts.append(
                        [
                            uid,
                            utc(first),
                            slot,
                            utc(t),
                            difference,
                            math.fsum(new.values()),
                            math.fsum(abs(x) for x in new.values()),
                        ]
                    )
                    target = dict(official, weights=new)
                adjusted = dict(decision, targets={uid: target})
            advance(state, Path(name), uid, adjusted, market, charge, terminal)
        if slot == 0 and first == meta["start"]:
            check(state, read(BOOK / uid / "paper.json"), stop)
        _, ledger = account(
            Path(name), state, first, stop, events[first][0]["before"], events[stop][0]["before"]
        )
    assert not ledger.missing and not any(r["invalid"] for r in state["hours"])
    nav = peak = 10000.0
    worst = 0.0
    last = []
    for r in state["hours"]:
        gain = math.fsum(r["pnl"].values())
        nav += gain
        peak = max(peak, nav)
        worst = max(100 * (1 - nav / peak), worst)
        if r["start"] >= meta["start"] + 21600:
            last.append(gain)
    assert abs(nav - 10000 - ledger.net) < 1.0e-6
    label = "组合平均" if slot == 12 else "已登记时点" if not slot else f"推迟{6 * slot}小时"
    return [
        uid,
        utc(first),
        slot,
        label,
        len(state["hours"]),
        ledger.net,
        ledger.net / len(state["hours"]),
        worst,
        ledger.count,
        ledger.fee,
        ledger.spread,
        ledger.reserve,
        ledger.funding,
        math.fsum(last) if last else None,
    ], shifts


def main(stop):
    spec, events, receipts = collect(stop)
    start = spec["start"]
    assert stop > start
    calendar = {}
    notes = {}
    for t in range(start, stop, 21600):
        calendar[t], notes[str(t)] = plans(t)
    records = []
    decisions = []
    for first in range(start, stop, 21600):
        for name in GROUPS:
            for slot in range(13):
                row, details = path(name, slot, first, stop, events, spec, calendar)
                if slot == 0:
                    base = row[5]
                row.append(row[5] - base)
                records.append(row)
                decisions.extend(details)
    folder = ROOT / str(stop)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, header, rows in [
        (
            "summary",
            "账户 开始UTC 编号 方案 小时 净收益 每小时 最大回撤 成交次数 手续费 价差滑点 退出成本 资金费 后六小时内收益 相对原方案",
            records,
        ),
        ("exposure", "账户 开始UTC 编号 时点UTC 目标变动绝对值 净敞口 总持仓", decisions),
    ]:
        target = folder / (label + ".csv")
        assert all(len(r) == len(header.split()) for r in rows)
        write(
            target,
            header.split(),
            [[(round(x, 8) or 0.0) if isinstance(x, float) else x for x in r] for r in rows],
        )
        files[target.name] = digest(target)
    frozen(
        folder / "evidence.json",
        dict(
            plan=PLAN,
            script=digest(Path(__file__)),
            trial=TRIAL,
            through=stop,
            schedules=notes,
            markets=receipts,
            files=files,
        ),
    )
    print(
        utc(stop),
        len(records),
        len(decisions),
        [(r[0], r[1], round(r[5], 4), round(r[-1], 4)) for r in records if r[2] == 12],
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
