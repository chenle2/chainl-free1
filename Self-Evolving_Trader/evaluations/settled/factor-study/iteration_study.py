from __future__ import annotations

import argparse
import hashlib
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from assemble import align, apply_patches, ARCHIVE, POOLS, ROOT
from sim.basket import utc, timestamp
from sim.engine import ExecutionCosts
from sim.group_ledger import read
from sim.market_state import recent_observations, signals
from sim.position_signals import load
from sim.rate_fit import month_edges
from sim.regime_replay import Experiment, save_sample, load_sample
from sim.strategy_replay import registry, PRICE, DIRECT, LIQUID, hours_market
from sim.validate_accounts import periods
from microstructure.watch import atomic_json

LOC = Path("/home/cl/chainl-free/state/perp")
LIVE = Path("evaluations/live")
CACHE = {2022: Path("evaluations/winter-ml"), 2023: Path("evaluations/prior-ml")} | {
    y: Path("evaluations/rate-ml") for y in range(2024, 2027)
}
MARKPATH = ROOT.parent / "minute-risk"
MARKS = {timestamp(k[:10]): MARKPATH for k in read(MARKPATH / "manifest.json")}
COST = ExecutionCosts(10.0, 3.0, 5.0)
PRICE_START = timestamp("2026-01-01")
STUDY = ROOT / "iteration"
BUNDLE = STUDY / "frozen"
MEMORY = {}


def profiles():
    if not MEMORY:
        MEMORY.update(registry(LIVE, LOC, LOC / "synchronized"))
        assert len(MEMORY) == 82
    return MEMORY


def extra(panel, watch):
    index = align(panel, 40 * 24)
    apply_patches(panel, index)
    return recent_observations(index, watch, panel)


def matched(a, b, price):
    all_models = profiles()
    if price:
        month = hours_market(LOC, a, b, lambda p: extra(p, load(ARCHIVE, p).entries))
        for item in all_models.values():
            if item.group == PRICE:
                yield Experiment(item, month, month.context, None, COST)
        return
    mm = {k: v.model for k, v in all_models.items() if v.group == LIQUID}
    mo = next(periods(POOLS, CACHE, mm, a, b, MARKS))
    panel = mo.view.panel
    watch = load(ARCHIVE, panel).entries
    context = signals(panel, extra(panel, watch))
    mo.models.update({k: v.model for k, v in all_models.items() if v.group == DIRECT})
    for item in all_models.values():
        if item.group != PRICE:
            yield Experiment(item, mo, context, watch, COST)


def path_for(a):
    return BUNDLE / utc(a)[:7]


def freeze(phase):
    a, b, price, repeat = phase
    folder = path_for(a)
    compared = 0
    trades = 0
    failures = 0
    for trial in matched(a, b, price):
        prof = trial.profile
        output = folder / (prof.key + ".npz")
        if repeat or not output.is_file():
            block = trial.alternatives()
            save_sample(folder, block)
        sample = load_sample(output)
        assert (
            sample.start == a
            and sample.end == b
            and sample.key == prof.key
            and sample.version == prof.version
        )
        failures += int((sample.stats[:, :, 6] >= 0).sum())
        compared += sample.stats.shape[0] * sample.stats.shape[1]
        trades += int(sample.stats[:, :, 4].sum())
    print(utc(a)[:7], price, compared, trades, failures, flush=True)
    return compared, trades, failures


def work(args, func):
    datepairs = month_edges(args.start, args.end)
    jobs = [(a, b, x, args.repeat) for a, b in datepairs for x in (False, True) if not x or a >= PRICE_START]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        counts = np.asarray(list(pool.map(func, jobs)))
    print(len(jobs), counts.sum(0).tolist(), flush=True)


def options():
    cli = argparse.ArgumentParser()
    cli.add_argument("start", type=timestamp)
    cli.add_argument("end", type=timestamp)
    cli.add_argument("workers", type=int)
    cli.add_argument("--repeat", action="store_true")
    return cli.parse_args()


def inventory():
    versions = {k: v.version for k, v in profiles().items()}
    stats = {
        str(p.relative_to(BUNDLE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(BUNDLE.glob("*/*.npz"))
    }
    atomic_json(STUDY / "identity.json", dict(versions=versions, archives=stats))
    print(len(versions), len(stats), flush=True)


if __name__ == "__main__":
    work(options(), freeze)
    inventory()
