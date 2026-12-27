from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import math
import sys
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from family_review import ROOT, SOURCE, CASES
from reserved_factors import Windowed
from paired_engine import history, planned, config, GROUPS
from loss_engine import LABELS, decompose, tracked

BASE = ROOT / "loss-sources"
ID = "d0f753d36c7fb863a4b76e8a8863d626310d1a67cd433636267babe35a7c7616"
PARTICIPANTS = ("regime-half", "base-relative", "relative-ratio-buffer", "ridge-short")


def setup(y, o):
    e = history(y, o, "regular", PARTICIPANTS)
    p = ROOT / "score-inputs" / f"{y}-{o}.json"
    assert read(p)["sha"] == digest(p.with_suffix(".npz"))
    with np.load(p.with_suffix(".npz"), allow_pickle=False) as x:
        control = x["values"][0]
        assert np.array_equal(x["clock"], e.proposal["clock"])
    np.testing.assert_allclose(control[1], e.proposal["targets"][:, 0], atol=1.0e-8, rtol=0)
    methods = {
        name: (e.proposal["targets"][:, i], e.proposal["seen"][:, i]) for i, name in enumerate(GROUPS[:3])
    }
    methods["base-relative"] = (control[0], np.ones(len(control[0]), dtype=bool))
    return e, methods, digest(p)


def annual(e, orders, template, lag):
    engine = Windowed(lag, template["scenario"]["costs"], e.quotes)
    engine.ends = {utc(a)[:7]: b for a, b, *_ in e.months}
    paths = []
    portfolio = []
    capital = 10000.0
    costs = 0.0
    for start, end, v, w, active in orders:
        ledger, trades, coins, pos, gains = tracked(v, template, start, end, w, active, engine, 0, capital)
        capital = ledger[-1][2]
        delta = decompose(v, pos, ledger, w, active)
        np.testing.assert_allclose(gains.sum(1), delta[:, 6], atol=1.0e-7, rtol=0)
        assert abs(math.fsum(coins.values()) - delta[:, 6].sum()) < 1.0e-6
        costs += math.fsum(x[4] for x in trades)
        paths.append(delta)
        portfolio.append((v.panel.symbols, gains))
    assert not engine.tally["estimated"]
    return np.vstack(paths), portfolio, len(engine.records), costs


def worst(e, positions, factors):
    dates = e.proposal["clock"]
    path = 10000.0 + np.r_[0.0, factors[:, 6].cumsum()]
    dd = 100 * (1.0 - path / np.maximum.accumulate(path))
    low = int(np.argmax(dd))
    peak = int(np.argmax(path[: low + 1]))
    recover = np.flatnonzero(path[low:] >= path[peak] - 1.0e-7)
    when = low + int(recover[0]) if len(recover) else None
    initial = int(dates[0])
    values = factors[peak:low, :7].sum(0)
    assert low > peak and abs(path[peak] + values[6] - path[low]) < 1.0e-6
    credits = {}
    for (names, amounts), (_l, _r, _v, _n, a, b) in zip(positions, e.months, strict=True):
        left = max(a, peak)
        right = min(b, low)
        if right <= left:
            continue
        for s, v in zip(names, amounts[left - a : right - a].sum(0), strict=True):
            credits[s] = credits.get(s, 0.0) + v
    assert abs(math.fsum(credits.values()) - values[6]) < 1.0e-6
    biggest = min(credits, key=credits.get)
    return [
        utc(initial + 3600 * peak),
        utc(initial + 3600 * low),
        utc(initial + 3600 * when) if when else "",
        low - peak,
        path[peak],
        path[low],
        dd[low],
        *values,
        biggest,
        credits[biggest],
    ], credits


def run(job):
    year, o = job
    e, methods, proof = setup(year, o)
    indexes = []
    data = []
    episodes = []
    contracts = []
    for uid in PARTICIPANTS:
        template = config(uid, "regular")
        for phase in range(6):
            positions, valid = methods[uid]
            schedule = planned(e.months, phase, positions, valid)
            for lag in (0, 60, 180):
                key = [year, o, uid, phase, lag]
                values, portfolio, number, charges = annual(e, schedule, template, lag)
                original, count, cost, signature = e.reference[uid, phase, lag]
                assert count == number and abs(cost - charges) < 1.0e-6
                np.testing.assert_allclose(values[:, 6], original, atol=1.0e-6, rtol=0)
                row, coins = worst(e, portfolio, values)
                data.append(values)
                indexes.append([*key, len(values), original.sum(), number, charges, signature])
                episodes.append([*key, *row])
                contracts.extend([*key, n, v] for n, v in coins.items())
        print(job, uid, len(data), flush=True)
    assert len(data) == 72
    path = BASE / f"{year}-{o}"
    path.mkdir(exist_ok=True, parents=True)
    files = {}
    prefix = "年 剔除LAB 账户 起点 延迟 "
    for name, headers, records in [
        ("ledger", "小时 净收益 成交数 交易成本 参照", indexes),
        (
            "losses",
            "高点UTC 低点UTC 恢复UTC 持续小时 高点净值 低点净值 回撤百分比 "
            + " ".join(LABELS[:7])
            + " 首要合约 首要合约贡献",
            episodes,
        ),
        ("contract", "合约 净收益", contracts),
    ]:
        file = path / (name + ".csv")
        columns = (prefix + headers).split()
        assert all(len(r) == len(columns) for r in records)
        write_csv(file, columns, records)
        files[file.name] = digest(file)
    np.savez_compressed(path / "hourly.npz", data=np.stack(data), clock=e.proposal["clock"])
    files["hourly.npz"] = digest(path / "hourly.npz")
    frozen(
        path / "proof.json",
        dict(
            plan=ID,
            program=digest(Path(__file__)),
            engine=digest(SOURCE / "loss_engine.py"),
            inputs=e.source,
            score=proof,
            files=files,
            columns=LABELS,
        ),
    )
    return year, o, len(data), len(contracts), len(data) * len(e.proposal["clock"])


def main(workers):
    plan = ROOT / "loss-sources.json"
    expected = read(plan)
    assert digest(plan) == ID and expected["models"] == list(PARTICIPANTS)
    assert all(digest(ROOT / k) == v for k, v in expected["sources"].items())
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(run, CASES)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
