from __future__ import annotations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np
from sim.attribution import midpoint, account
from sim.basket import utc
from sim.group_ledger import read, frozen, advance
from sim.live_table import write
from sim.trader_view import checksum
from sim.paper import new_account
from sim.regime_observation import digest
from capital_control import collect, BOOK, check, TRIAL
from minute_table import OUT

BASE = ("regime-half", "relative-ratio-buffer", "ridge-short")
TITLES = (
    "岭回归空头",
    "岭回归空头减半",
    "岭回归空头与等权多头",
    "岭回归空头与持仓差异多头",
    "持仓差异多头与等权空头",
    "持仓差异优先留仓",
    "反弹减半",
    "持仓差异对冲一半",
    "持仓差异对冲全部",
    "等权对冲一半",
    "等权对冲全部",
    "净方向一侧缩减一半",
    "净方向一侧缩减全部",
)


def adjust(index, original, direct, active):
    net = original.sum(1, keepdims=True)
    threshold = abs(net) > 0.05
    proportion = 0.5 if index % 2 else 1.0
    base = abs(original).sum(1, keepdims=True)
    ok = (~threshold[:, 0]) | active if index in (7, 8) else np.ones(len(net), bool)
    if index in (7, 8):
        secondary = np.where(direct * net < 0.0, abs(direct) * 2.0, 0.0)
    elif index in (9, 10):
        secondary = np.full_like(original, 1.0 / original.shape[1])
    else:
        same = np.where(original * net > 0.0, abs(original), 0.0)
        secondary = same / np.maximum(1.0e-10, same.sum(1, keepdims=True))
    positions = original - proportion * np.where(threshold, net, 0.0) * secondary
    result = positions * np.minimum(1.0, base / np.maximum(1.0e-10, abs(positions).sum(1, keepdims=True)))
    values = np.clip(result, -0.25, 0.25)
    assert np.all(abs(values).sum(1) <= base[:, 0] + 1.0e-7)
    return values, ok


def rules(data):
    raw = data["targets"]
    standard = raw[:, 0]
    direct = raw[:, 1]
    hedge = raw[:, 2]
    gap = data["seen"][:, 1]
    all_times = np.ones(len(raw), bool)
    positive = np.maximum(direct, 0.0)
    assert np.all(hedge <= 0.0) and np.isfinite(raw).all()
    np.testing.assert_allclose(positive[gap].sum(1), 0.5, rtol=0, atol=1.0e-9)
    mass = -hedge.sum(1, keepdims=True)
    equal = 0.5 / hedge.shape[1]
    yield hedge, all_times
    yield hedge * 0.5, all_times
    yield hedge * 0.5 + mass * equal, all_times
    yield hedge * 0.5 + mass * positive, gap | (mass[:, 0] < 1.0e-10)
    yield positive - equal, gap
    yield direct, gap
    yield standard, all_times
    for idx in range(7, len(TITLES)):
        yield adjust(idx, standard, direct, gap)


PROTOCOL = "a3cc1c92bbf126a983858e0a1e566feda7101b7ccdf3f943be06d42aea54036d"
DECLARATION = OUT / "short-stress-live.json"
ROOT = BOOK.parent / "forward-desk" / "side-pairs"
T0 = 1798336800
OPEN = 1798358400
END = 1798380000


def source():
    assert digest(BOOK / "trial.json") == TRIAL and digest(DECLARATION) == PROTOCOL
    info = read(DECLARATION)
    assert (info["first"], info["end"], info["base"]) == (OPEN, END, 10000.0)
    assert all(digest(OUT / k) == v for k, v in info["sources"].items())
    history = read(OUT / "side-allocation/manifest.json")
    path = Path(__file__).with_name("pair_sides.py")
    original = path.read_text()
    assert all(digest(OUT / "side-allocation" / k) == v for k, v in history["files"].items())
    for sub, signature in history["sources"].items():
        file = OUT / "side-allocation" / sub / "completed.json"
        assert digest(file) == signature and read(file)["code"] == digest(path)
    shared = original[original.index("BASE = (") : original.index("def settle(")].strip()
    assert shared in Path(__file__).read_text()
    return digest(path)


def inputs(at):
    assert at in (T0, OPEN)
    identity = source()
    event = BOOK / "events" / str(at)
    d = event / "decision.json"
    proof = read(BOOK / f"witness/{at}.json")
    trial = read(BOOK / "trial.json")
    assert proof["decision"] == digest(d) and proof["received"] < at * 1000
    order = read(d)
    assert order["issued_ms"] <= proof["received"] and order["trial"] == TRIAL
    symbols = trial["symbols"]
    targets = np.zeros((1, 3, len(symbols)))
    for i, k in enumerate(BASE):
        signal = order["targets"][k]
        assert signal["stride"] == 6 and signal["rate"] and signal["due"]
        assert signal["volume"] == order["targets"]["ridge-short"]["volume"]
        assert signal["threshold"] == 0.005
        targets[0, i] = [signal["weights"][s] for s in symbols]
    positioned = {}
    for index, (values, enabled) in enumerate(rules(dict(targets=targets, seen=np.ones((1, 3), bool)))):
        assert (
            enabled[0]
            and np.all(np.isfinite(values))
            and abs(values).sum() <= 1.000001
            and abs(values).max() <= 0.250001
        )
        positioned[str(index)] = dict(
            title=TITLES[index], allocation=dict(zip(symbols, values[0].tolist(), strict=True))
        )
    assert len(positioned) == 13
    return dict(
        plan=PROTOCOL,
        code=digest(Path(__file__)),
        method=identity,
        trial=TRIAL,
        start=at,
        order=digest(d),
        pairs=positioned,
    )


def verify_plan(at):
    saved = ROOT / f"portfolio-{at}.json"
    proof = read(saved)
    profile = inputs(at)
    assert all(proof[k] == v for k, v in profile.items())
    clock = proof["issued_ms"]
    assert clock >= read(BOOK / f"witness/{at}.json")["received"]
    if at == OPEN:
        assert read(DECLARATION)["issued_ms"] < clock < at * 1000
    print(utc(at), clock, digest(saved))
    return proof


def seal(at):
    config = inputs(at)
    ROOT.mkdir(exist_ok=True, parents=True)
    order = ROOT / f"portfolio-{at}.json"
    if not order.exists():
        issued = time.time_ns() // 1000000
        if at == OPEN:
            assert issued < 1000 * at
        frozen(order, dict(**config, issued_ms=issued))
    verify_plan(at)


def trial(uid, first, stop, profile, markets):
    actual = read(BOOK / "ridge-short/model.json")
    config = profile["pairs"][str(uid)]
    state = new_account(
        actual, checksum(dict(plan=PROTOCOL, pair=uid, settings=config, engine=profile["code"])), first
    )
    history = []
    with TemporaryDirectory() as temp:
        for t in range(first, stop + 1, 3600):
            market, sig, payment, terminal = markets[t]
            patch = None
            if sig:
                primary = sig["targets"]["ridge-short"]
                assert primary["due"] == (t == first)
                allocation = dict(primary, reinvest=False, weights=config["allocation"])
                patch = dict(sig, targets={str(uid): allocation})
            advance(state, Path(temp), str(uid), patch, market, payment, terminal)
            if not terminal:
                amounts = [
                    p["qty"] * midpoint(market["entries"][s]["book"]) for s, p in state["positions"].items()
                ]
                history.append(
                    [
                        uid,
                        utc(t),
                        math.fsum(amounts),
                        math.fsum(abs(v) for v in amounts),
                        sum(abs(v) > 1.0e-8 for v in amounts),
                    ]
                )
        assert not state["invalid"] and not any(x["invalid"] for x in state["hours"])
        if first == T0 and uid in (0, 5, 6):
            sample = read(
                BOOK / {0: "ridge-short", 5: "relative-ratio-buffer", 6: "regime-half"}[uid] / "paper.json"
            )
            check(state, sample, stop)
        length = len(state["hours"])
        if length:
            values, net = account(
                Path(temp), state, first, stop, markets[first][0]["before"], markets[stop][0]["before"]
            )
            assert net.missing == 0
            gross = net.price_pnl + net.spread
            charges = net.spread, net.fee, net.funding, net.reserve
            score = net.net
            assert abs(score - gross + math.fsum(charges)) < 1.0e-6
            assets = {s: row.net for s, row in values.items()}
        else:
            score = gross = 0.0
            charges = (0.0, 0.0, 0.0, 0.0)
            assets = dict.fromkeys(state["positions"], 0.0)
    assert len(history) == max(length, 1) and length * 3600 == stop - first
    peak = nav = 10000.0
    risk = 0.0
    periods = []
    for row in state["hours"]:
        gain = math.fsum(row["pnl"].values())
        nav += gain
        peak = max(peak, nav)
        risk = max(risk, (1.0 - nav / peak) * 100)
        periods.append([uid, utc(row["start"]), gain, nav - 10000, risk])
    assert abs(score - nav + 10000.0) < 1.0e-6
    orders = [
        [uid, r["symbol"], r["ts"], r["quantity"], r["price"], r["fee"], r["book_sha256"]]
        for r in state["trades"]
    ]
    details = [
        uid,
        config["title"],
        length,
        score,
        score / length if length else None,
        risk,
        len(orders),
        gross,
        *charges,
        history[0][2],
        history[0][3],
        history[0][4],
    ]
    return details, [[uid, s, value] for s, value in assets.items()], orders, periods, history


def score(start, stop):
    assert start in (T0, OPEN) and start <= stop <= min(END, start + 21600)
    if start == T0:
        assert stop == 1798347600
    order = verify_plan(start)
    meta, markets, receipts = collect(stop)
    assert meta["capital"] == 10000
    if start == stop:
        base = BOOK / f"events/{start}"
        markets[start] = (markets[start][0], read(base / "decision.json"), read(base / "funding.json"), False)
        for k in ("decision.json", "funding.json"):
            receipts[str(start)][k] = digest(base / k)
    results = []
    contributions = []
    fills = []
    curve = []
    exposure = []
    for uid in range(len(TITLES)):
        detail, assets, deals, periods, amounts = trial(uid, start, stop, order, markets)
        results.append(detail)
        contributions.extend(assets)
        fills.extend(deals)
        curve.extend(periods)
        exposure.extend(amounts)
    folder = ROOT / f"{start}-{stop}"
    folder.mkdir(exist_ok=True, parents=True)
    tables = {}
    for f, title, rows in [
        (
            "summary",
            "编号 策略 小时 净收益 每小时 最大回撤 成交数 中间价损益 价差滑点 手续费 资金费 退出成本 首笔后净持仓 首笔后总持仓 初始持仓数",
            results,
        ),
        ("orders", "编号 合约 时刻 数量 成交价 手续费 摘要", fills),
        ("positions", "编号 时间 净持仓 总持仓 合约数", exposure),
        ("curve", "编号 时间 本期收益 累计收益 最大回撤", curve),
        ("coins", "编号 合约 合约净收益", contributions),
    ]:
        file = folder / (f + ".csv")
        assert all(len(row) == len(title.split()) for row in rows)
        write(
            file,
            title.split(),
            [[(round(v, 8) or 0.0) if isinstance(v, float) else v for v in row] for row in rows],
        )
        tables[file.name] = digest(file)
    accepted = None
    if stop == END:
        accepted = (
            all(results[3][3] > results[i][3] for i in (0, 1, 2))
            and results[3][3] > 0
            and results[3][5] <= results[0][5]
        )
    frozen(
        folder / "evidence.json",
        dict(
            plan=PROTOCOL,
            inputs=digest(ROOT / f"portfolio-{start}.json"),
            trial=TRIAL,
            prospective=start == OPEN,
            first=start,
            stop=stop,
            markets={str(t): receipts[str(t)] for t in range(start, stop + 1, 3600)},
            files=tables,
            accepted=accepted,
        ),
    )
    print(utc(stop), len(results), len(fills), len(curve))
    print([(r[0], round(r[3], 4), round(r[5], 4), round(r[12], 2), round(r[13], 2)) for r in results[:7]])


if __name__ == "__main__":
    if sys.argv[1] == "pre":
        seal(int(sys.argv[2]))
    elif sys.argv[1] == "check":
        verify_plan(int(sys.argv[2]))
    elif sys.argv[1] == "measure":
        score(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise ValueError("模式不支持")
