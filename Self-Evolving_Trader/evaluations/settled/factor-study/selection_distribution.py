from pathlib import Path
import sys, math
from itertools import combinations
import numpy as np
from sim.paper import new_account, charge, record_hour, managed_fill
from sim.rate_live import set_budget
from sim.basket import utc
from sim.attribution import midpoint
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.live_table import write
from minute_table import OUT
from capital_control import collect, BOOK, TRIAL

PLAN = "2bb4c50254cc37f5fa435d0b36a6b156786c25977816a8bfa696bf553c100703"
DEST = BOOK.parent / "forward-desk" / "short-selection"
CHOSEN = ("ridge-short", "growth-short", "rate-short", "cycle-momentum")


def decision(tape, name):
    raw = tape["targets"][name]
    signed = [(s, w) for s, w in raw["weights"].items() if w]
    if not raw["due"] or len(signed) != 4 or any(abs(w + 0.25) > 1.0e-9 for s, w in signed):
        return None
    return frozenset(s for s, w in signed)


def portfolio(first, model, identity, names, tapes):
    state = new_account(model, identity, first)
    balances = []
    forced = 0
    costs = model["scenario"]["costs"]
    for t, (market, signal, paid, terminal) in tapes.items():
        record_hour(state, t, market["quotes"], books=market["before"])
        if any(x is None for x in state["mark"]["nav"].values()):
            raise ValueError(f"{utc(t)} 可见盘口不足")
        balances.append(10000 + math.fsum(state["mark"]["nav"].values()))
        if terminal:
            continue
        prior = signal["targets"]["ridge-short"]
        assert prior["due"] == (t == first) and prior["stride"] == 6 and not prior["reinvest"]
        inst = dict(prior, weights={s: (-0.25 if s in names else 0.0) for s in state["positions"]})
        set_budget(state, dict(allocation=inst), market["quotes"])
        assert not state["invalid"]
        charge(state, paid["rows"])
        if not inst["due"]:
            continue
        forced += int(not inst["scheduled"])
        for s in names:
            entry = market["entries"][s]
            fill = managed_fill(
                state["positions"][s], s, inst, entry["book"], entry["rules"], 10000.0, costs, entry["time"]
            )
            if fill:
                state["trades"].append(fill)
        if t == first:
            gross = math.fsum(
                abs(state["positions"][s]["qty"]) * midpoint(market["entries"][s]["book"]) for s in names
            )
    nav = np.array(balances)
    assert nav.min() > 0 and len(state["hours"]) + 1 == len(balances)
    gain = math.fsum(state["mark"]["nav"].values())
    peak = 100 * max(1.0 - nav / np.maximum.accumulate(nav))
    return state, [
        gross,
        gain,
        peak,
        len(state["trades"]),
        forced,
        math.fsum(x["fee"] for x in state["trades"]),
        math.fsum(p["funding"] for p in state["positions"].values()),
    ]


def neutralize(x):
    if type(x) in (float, np.float64):
        return round(float(x), 8) or 0.0
    return x


def check(name, stop, account):
    actual = read(BOOK / name / "paper.json")
    for row, original in zip(account["hours"], [r for r in actual["hours"] if r["end"] <= stop], strict=True):
        for sym in account["positions"]:
            assert abs(row["pnl"][sym] - original["pnl"][sym]) < 1.0e-7
    before = sorted(
        [x for x in actual["trades"] if x["ts"] < stop * 1000], key=lambda r: (r["ts"], r["symbol"])
    )
    for left, right in zip(
        before, sorted(account["trades"], key=lambda r: (r["ts"], r["symbol"])), strict=True
    ):
        assert left["ts"] == right["ts"] and left["symbol"] == right["symbol"]
        for k in ("price", "quantity", "fee"):
            assert abs(left[k] - right[k]) < 1.0e-7


def analyze(first, span):
    assert digest(OUT / "entry-percentiles.json") == PLAN
    stop = first + 3600 * span
    meta, events, stamps = collect(stop)
    assert first in (meta["start"], meta["start"] + 21600) and span in (0, 1, 6)
    if span == 0:
        assert first == meta["start"]
    tapes = {t: v for t, v in events.items() if t >= first}
    assert len(tapes) == span + 1
    plan = tapes[first][1]
    selected = {name: decision(plan, name) for name in CHOSEN}
    for row in list(tapes.values())[: max(1, span)]:
        current = row[1]["targets"]["ridge-short"]
        assert all(row[1]["targets"][name]["volume"] == current["volume"] for name in CHOSEN)
    ref = read(BOOK / "ridge-short/model.json")
    p = meta["symbols"]
    res = []
    shortfalls = []
    found = {}
    for names in combinations(p, 4):
        key = frozenset(names)
        try:
            state, values = portfolio(first, ref, meta["versions"]["ridge-short"], names, tapes)
        except ValueError as e:
            if "盘口不足" not in str(e) and "可见深度不足" not in str(e):
                raise
            shortfalls.append([",".join(names), str(e)])
            continue
        paired = []
        for name, other in selected.items():
            if key != other:
                continue
            if first == meta["start"]:
                check(name, max(stop, first + 3600), state)
            found[name] = len(res)
            paired.append(name)
        res.append(
            [",".join(names), int("EVAAUSDT" in key), int("AKEUSDT" in key), *values, ",".join(paired)]
        )
    assert len(res) + len(shortfalls) == math.comb(len(p), 4) == 4845
    whole = np.array([r[1:6] for r in res])
    output = []
    for name, ix in found.items():
        evaa, ake, risk, value, dd = whole[ix]
        same = np.abs(whole[:, 2] - risk) <= 100
        edge = (whole[:, 0] == evaa) & (whole[:, 1] == ake)
        for label, mask in (
            ("全部", np.ones(len(whole), bool)),
            ("金额接近", same),
            ("金额接近且EVAA及AKE入选情况一致", same & edge),
        ):
            assert mask[ix]
            a = whole[mask, 3]
            b = whole[mask, 4]

            def percentile(x, q):
                return float(100 * (np.mean(x < q - 1.0e-8) + np.mean(abs(x - q) <= 1.0e-8) / 2))

            median = float(np.median(a))
            output.append(
                [
                    name,
                    label,
                    len(a),
                    res[ix][0],
                    risk,
                    value,
                    median,
                    value - median,
                    percentile(a, value),
                    100 * float(np.mean(a < 0)),
                    float(np.quantile(a, 0.05)),
                    float(np.quantile(a, 0.95)),
                    dd,
                    percentile(b, dd),
                    int(len(a) < 20),
                ]
            )
    target = DEST / f"{first}-{span}"
    target.mkdir(exist_ok=True, parents=True)
    files = {}
    for fname, head, rows in [
        ("paths", "合约 EVAA AKE 初始名义持仓 净收益 回撤 成交数 非计划调仓 手续费 资金费 对应策略", res),
        (
            "summary",
            "账户 参照 组合数 入选合约 初始名义持仓 净收益 中位数 超额 净收益百分位 亏损比例 第5百分位 第95百分位 回撤 回撤百分位 同类少于20",
            output,
        ),
        ("insufficient", "合约 原因", shortfalls),
    ]:
        file = target / (fname + ".csv")
        assert all(len(r) == len(head.split()) for r in rows)
        write(file, head.split(), [[neutralize(v) for v in r] for r in rows])
        files[file.name] = digest(file)
    frozen(
        target / "verified.json",
        dict(
            first=first,
            period=span,
            program=digest(Path(__file__)),
            plan=PLAN,
            trial=TRIAL,
            quotes={str(t): stamps[str(t)] for t in tapes},
            missing=len(shortfalls),
            rows=len(res),
            skipped=[name for name in CHOSEN if name not in found],
            files=files,
        ),
    )
    print(utc(first), span, len(res), len(shortfalls), len(found))
    print(
        [
            (r[0], r[2], round(r[5], 3), round(r[7], 3), round(r[8], 2))
            for r in output
            if r[1].endswith("一致")
        ]
    )


if __name__ == "__main__":
    analyze(int(sys.argv[1]), int(sys.argv[2]))
