from pathlib import Path
import math, sys
from tempfile import TemporaryDirectory
from sim.paper import new_account
from sim.basket import utc
from sim.group_ledger import advance, verify, read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.attribution import midpoint
from minute_table import OUT

BOOK = Path("evaluations/live/forward")
DEST = BOOK.parent / "forward-desk" / "capital-check"
TRIAL = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"
METHOD = "f74344b984a666097e788bba5673d95dc21c980fa9ad97d147d3a54e75c783ad"


def collect(stop):
    assert digest(BOOK / "trial.json") == TRIAL and digest(OUT / "family-benchmark.json") == METHOD
    manifest = read(BOOK / "trial.json")
    first = manifest["start"]
    assert verify(BOOK)["through"] >= stop and first <= stop <= manifest["end"] and stop % 3600 == 0
    events = {}
    proof = {}
    for at in range(first, stop + 1, 3600):
        folder = BOOK / "events" / str(at)
        terminal = stop > first and at == stop
        keys = ["market.json"] if terminal else ["market.json", "decision.json", "funding.json"]
        proof[str(at)] = {s: digest(folder / s) for s in keys}
        event, signal, payment = (
            read(folder / k) if k in keys else None for k in ["market.json", "decision.json", "funding.json"]
        )
        events[at] = event, signal, payment, terminal
    return manifest, events, proof


def check(state, truth, stop):
    before = [r for r in truth["trades"] if r["ts"] < 1000 * stop]
    assert len(before) == len(state["trades"])
    for x, y in zip(before, state["trades"], strict=True):
        assert (x["ts"], x["symbol"], x["book_sha256"]) == (y["ts"], y["symbol"], y["book_sha256"])
        for name in ("quantity", "price", "fee"):
            assert math.isclose(x[name], y[name], rel_tol=1e-11, abs_tol=1e-8)
    hours = [h for h in truth["hours"] if h["end"] <= stop]
    for actual, replay in zip(hours, state["hours"], strict=True):
        assert replay["start"] == actual["start"] and not replay["invalid"]
        for s, pnl in actual["pnl"].items():
            assert abs(replay["pnl"][s] - pnl) < 1e-7


def replay(manifest, uid, model, reinvest, events):
    state = new_account(model, manifest["versions"][uid], manifest["start"])
    evidence = []
    with TemporaryDirectory() as path:
        for at, (market, signal, paid, terminal) in events.items():
            copy = None
            if signal is not None:
                target = signal["targets"][uid]
                assert target.get("reinvest", False) == model.get("reinvest", False) and target["rate"]
                copy = dict(signal, targets={uid: dict(target, reinvest=reinvest)})
            advance(state, Path(path), uid, copy, market, paid, terminal)
            if terminal:
                continue
            decision = state["forecasts"][-1]["allocation"]
            exposure = [
                p["qty"] * midpoint(market["entries"][s]["book"]) for s, p in state["positions"].items()
            ]
            equity = state["capital"] + math.fsum(state["mark"]["nav"].values())
            budget = 0.98 * (equity if reinvest else min(equity, state["capital"]))
            evidence.append(
                [
                    uid,
                    int(reinvest),
                    utc(at),
                    int(decision["scheduled"]),
                    int(decision["due"]),
                    int(decision["due"] and not decision["scheduled"]),
                    equity,
                    budget,
                    math.fsum(exposure),
                    math.fsum(abs(x) for x in exposure),
                ]
            )
    assert not state["invalid"] and all(not h["invalid"] for h in state["hours"])
    return state, evidence


def measure(state):
    returns = [math.fsum(h["pnl"].values()) for h in state["hours"]]
    peak = nav = state["capital"]
    draw = 0.0
    for gain in returns:
        nav += gain
        peak = max(peak, nav)
        draw = max(draw, 100 * (1 - nav / peak))
    assert abs(nav - 10000 - math.fsum(state["mark"]["nav"].values())) < 1e-6
    return [
        math.fsum(returns),
        draw,
        len(state["trades"]),
        math.fsum(r["fee"] for r in state["trades"]),
        math.fsum(math.fsum(x["amounts"].values()) for x in state["charges"]),
    ]


def main(stop):
    meta, events, proof = collect(stop)
    first = meta["start"]
    length = (stop - first) // 3600
    rows = []
    lines = []
    by_coin = []
    compare = {}
    for uid, model_sha in meta["versions"].items():
        path = BOOK / uid
        model = read(path / "model.json")
        truth = read(path / "paper.json")
        assert digest(path / "model.json") == model_sha and model["capital"] == 10000
        official = bool(model.get("reinvest"))
        cases = []
        for flag in [False, True]:
            state, exposure = replay(meta, uid, model, flag, events)
            assert len(state["hours"]) == length
            if official == flag or length <= 1:
                check(state, truth, max(stop, first + 3600))
            lines.extend(exposure)
            result = measure(state)
            if uid in ("ridge-short", "growth-short"):
                if flag in compare:
                    assert all(abs(a - b) < 1.0e-7 for a, b in zip(result, compare[flag], strict=True))
                compare[flag] = result
            cases.append((result, state))
        (regular, left), (growth, right) = cases
        effect = growth[0] - regular[0]
        changes = []
        for sym in meta["symbols"]:
            pair = [math.fsum(h["pnl"][sym] for h in s["hours"]) for s in (left, right)]
            changes.append(pair[1] - pair[0])
            by_coin.append([uid, sym, *pair, changes[-1]])
        assert abs(math.fsum(changes) - effect) < 1e-7
        rows.append(
            [uid, int(official), length, *regular, *growth, effect, effect / length if length else None]
        )
    assert len(rows) == 18 and len(compare) == 2 and sum(r[1] for r in rows) == 7
    folder = DEST / str(stop)
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for f, names, table in [
        (
            "comparison",
            "账户 原配置复投 小时 固定本金净收益 固定本金回撤 固定本金成交数 固定本金手续费 固定本金资金费 复投净收益 复投回撤 复投成交数 复投手续费 复投资金费 复投差额 每小时差额",
            rows,
        ),
        ("by-symbol", "账户 合约 固定本金净收益 复投净收益 复投差额", by_coin),
        (
            "by-hour",
            "账户 复投 调仓时间 计划调仓 执行调仓检查 非计划调仓检查 期初权益 仓位预算 净敞口 总持仓",
            lines,
        ),
    ]:
        out = folder / (f + ".csv")
        assert all(len(r) == len(names.split()) for r in table)
        write(
            out,
            names.split(),
            [[(round(x, 8) or 0.0) if isinstance(x, float) else x for x in r] for r in table],
        )
        files[out.name] = digest(out)
    frozen(
        folder / "evidence.json",
        dict(
            program=digest(Path(__file__)), trial=TRIAL, method=METHOD, events=proof, asof=stop, files=files
        ),
    )
    print(utc(stop), length, len(rows), len(lines), len(by_coin))
    print([(r[0], round(r[-2], 5)) for r in rows if r[1]])


if __name__ == "__main__":
    main(int(sys.argv[1]))
