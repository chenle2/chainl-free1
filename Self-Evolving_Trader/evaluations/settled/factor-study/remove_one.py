from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import sys, math
import numpy as np
from sim.basket import timestamp, utc, load_panel
from sim.group_ledger import read, frozen, advance, validate_events
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.net_rate import factors
from sim.paper import new_account

LIVE = Path("evaluations/live")
DEST = LIVE / "studies-next"
HOUR = 3600
IDS = ("rate-short", "equal-short")


def get_rank(source, root, stop):
    manifest = read(root / "trial.json")
    names = manifest["symbols"]
    start = manifest["start"]
    result = {}
    for t in range(start, stop, 6 * HOUR):
        key = root / "events" / str(t) / "decision.json"
        decision = read(key)
        p = load_panel(
            source, "1h", timestamp(manifest["asof"]) - 40 * 86400, decision["input_end"], universe=names
        )
        assert p.time[-1] + HOUR == t - HOUR and tuple(names) == tuple(p.symbols)
        matrix = factors(p)["skew", 672][-1]
        ordered = [names[j] for j in np.argsort(matrix, kind="stable")]
        prior = decision["targets"]["rate-short"]
        assert prior["due"] and {s for s, w in prior["weights"].items() if w < 0} == set(ordered[:4])
        result[str(t)] = dict(
            prior=digest(key), ranking=ordered, values=matrix.tolist(), asof=int(p.time[-1] + HOUR)
        )
    path = DEST / f"risk-order-{stop}.json"
    frozen(path, result)
    print(len(result), digest(path))


def simulate(root, stop):
    manifest = read(root / "trial.json")
    start = manifest["start"]
    names = manifest["symbols"]
    orders = read(DEST / f"risk-order-{stop}.json")
    assert len(names) == 20 and start < stop <= manifest["end"]
    rows = []
    cache = {}
    for t in range(start, stop + HOUR, HOUR):
        directory = root / "events" / str(t)
        book = read(directory / "market.json")
        decision = payment = None
        if t < stop:
            decision = read(directory / "decision.json")
            payment = read(directory / "funding.json")
            validate_events(manifest, decision, book, payment)
            if str(t) in orders:
                assert orders[str(t)]["prior"] == digest(directory / "decision.json")
        cache[t] = (decision, book, payment)
    for code in IDS:
        model = read(root / code / "model.json")
        control = read(root / code / "paper.json")
        curve = [math.fsum(v["pnl"].values()) for v in control["hours"] if v["start"] < stop]
        baseline = math.fsum(curve)
        for excluded in ["", *names]:
            for mode in ("原策略",) if not excluded else ("空置", "按排名补足"):
                state = new_account(model, control["model"], start)
                substitutions = []
                with TemporaryDirectory() as temp:
                    for point in range(start, stop + HOUR, HOUR):
                        orig, event, pay = cache[point]
                        ticket = None
                        if point < stop:
                            allocation = deepcopy(orig["targets"][code])
                            active = allocation["due"]
                            assert active == (str(point) in orders)
                            if active:
                                ranked = orders[str(point)]["ranking"]
                                full = ranked[:4] if code == "rate-short" else ranked
                                keep = [name for name in full if name != excluded]
                                if len(keep) < len(full) and mode == "按排名补足" and code == "rate-short":
                                    keep = [name for name in ranked if name != excluded][:4]
                                    substitutions.append(keep[-1])
                                denom = len(keep) if mode == "按排名补足" else len(full)
                                weights = {k: -1.0 / denom if k in keep else 0.0 for k in names}
                                if not excluded:
                                    assert all(
                                        abs(weights[k] - allocation["weights"][k]) < 1e-10 for k in names
                                    )
                            allocation["weights"] = dict(weights)
                            ticket = dict(orig, targets={code: allocation})
                        advance(state, Path(temp), code, ticket, event, pay, point == stop)
                        if excluded:
                            assert not state["positions"][excluded]["qty"]
                samples = [math.fsum(v["pnl"].values()) for v in state["hours"]]
                if not excluded:
                    np.testing.assert_allclose(samples, curve, atol=1.0e-7, rtol=0)
                    assert len(state["trades"]) == sum(x["ts"] < stop * 1000 for x in control["trades"])
                assert len(samples) == len(curve) == (stop - start) // HOUR
                net = math.fsum(samples)
                nav = 10000.0 + np.r_[0.0, np.cumsum(samples)]
                dd = 1.0 - nav / np.maximum.accumulate(nav)
                fees = math.fsum(x["fee"] for x in state["trades"])
                funding = math.fsum(math.fsum(z["amounts"].values()) for z in state["charges"])
                rows.append(
                    [
                        code,
                        mode,
                        excluded,
                        utc(start),
                        utc(stop),
                        len(curve),
                        baseline,
                        net,
                        net / len(curve),
                        net - baseline,
                        dd.max() * 100,
                        len(state["trades"]),
                        fees,
                        funding,
                        " ".join(substitutions),
                    ]
                )
    out = DEST / f"risk-replay-{stop}.csv"
    write_csv(
        out,
        [
            "对照",
            "处理",
            "排除合约",
            "开始",
            "结束",
            "小时",
            "原收益",
            "重放收益",
            "重放每小时",
            "增益",
            "回撤%",
            "成交数",
            "手续费",
            "资金费支出",
            "递补顺序",
        ],
        rows,
    )
    assert len(rows) == 82
    print(len(rows), digest(out))
    for r in rows:
        if r[2] in ("", "EVAAUSDT"):
            print(r[0], r[1], *[round(v, 4) for v in r[6:11]], r[-1])


if __name__ == "__main__":
    source = Path(sys.argv[1])
    root = source / "synchronized"
    stop = int(sys.argv[2])
    get_rank(source, root, stop)
    simulate(root, stop)
