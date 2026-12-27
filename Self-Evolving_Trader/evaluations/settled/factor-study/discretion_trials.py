from __future__ import annotations

import hashlib
import numpy as np
from dataclasses import replace

from iteration_study import work, options, matched, STUDY, utc, profiles, atomic_json
from iteration_walk import checked, path_for
from position_review import danger
from schedule_profiles import execute
from sim.regime_replay import risk_metrics
from sim.strategy_replay import PRICE

RUN = STUDY / "loss-tests"
SCHEDULE = ("一小时后", "信号解除", "定期复核")


def flags(alarm, dates, style):
    if style == "信号解除":
        return alarm
    if style == "一小时后":
        prior = np.vstack([np.zeros_like(alarm[:1]), alarm[:-1]])
        return alarm & (dates[:, None] | ~prior)
    idx = np.arange(len(dates))[:, None]
    notified = np.maximum.accumulate(np.where(alarm, idx, -1), axis=0)
    last = np.maximum.accumulate(np.where(dates[:, None], idx, 0), axis=0)
    return notified >= last


def model_outputs(experiment, baseline, delay):
    prof = experiment.profile
    prime = experiment.propose(prof.lag() + delay)
    context = experiment.context
    indices = np.arange(prime.first, len(context.clock))
    slot = indices - 1 - prime.lag
    cycle = 6 if prof.group == PRICE else prime.stride
    regular = np.arange(len(indices)) % cycle == 0
    weights = np.repeat(prime.proposals[0], prime.stride, axis=0)[: len(indices)]
    candidates = danger(context, slot, weights)
    if prof.group == PRICE:
        governing = danger(context, slot, prime.secondary[0])
    active = np.arange(len(indices)) % prime.stride == 0
    conditions = [(2, experiment.profile.cost)] if delay else [(0, prof.cost), (1, experiment.higher)]
    base = prof.capital if not prof.model.get("reinvest") else np.inf
    assert prof.capital == 10000.0 and prof.model.get("threshold", 0.005) == 0.005

    def inspect(warning, decision, original):
        if prof.group == PRICE:
            current = np.where(warning, weights * 0.5, weights)
            other = np.where(decision, prime.secondary[0] * 0.5, prime.secondary[0])
            paths = replace(prime, proposals=current[None], secondary=other[None])
        else:
            changed = np.r_[False, np.any(warning[1:] != warning[:-1], axis=1)]
            order = prime.prepared.copy()
            order[slot] = np.where(warning, weights * 0.5, weights)
        offset = 0
        if not original:
            offset = int(np.sum(np.any(warning, axis=1)))
        for tier, cost in conditions:
            if prof.group == PRICE:
                result = experiment.run(paths, 0, cost)
                stats = risk_metrics(result, prof.capital)
                pnl = result.hourly
            else:
                stats, pnl = execute(
                    experiment.market,
                    order,
                    prime.first,
                    prime.lag,
                    active | changed,
                    base,
                    cost,
                    original,
                    prime.stride,
                )
            if original:
                np.testing.assert_allclose(pnl, baseline.reference[tier], atol=1.0e-7, rtol=0.0)
            yield tier, stats, pnl, offset

    skip = np.zeros_like(weights, dtype=bool)
    for outcome in inspect(skip, skip, True):
        yield "原策略", *outcome
    for key, bad in candidates.items():
        issue = bad & (abs(weights) > 0.04)
        for style in SCHEDULE:
            challenged = flags(issue, regular, style)
            alternate = None
            if prof.group == PRICE:
                other = governing[key] & (abs(prime.secondary[0]) > 0.04)
                alternate = flags(other, regular, style)
            for outcome in inspect(challenged, alternate, False):
                yield key + " / " + style, *outcome


def collect(task):
    a, b, price, repeat = task
    folder = RUN / utc(a)[:7]
    folder.mkdir(exist_ok=True, parents=True)
    trials = 0
    collapsed = 0
    total = 0
    for trial in matched(a, b, price):
        name = trial.profile.key
        target = folder / (name + ".npz")
        if target.exists() and not repeat:
            continue
        baseline = checked(path_for(a) / target.name)
        groups = {}
        stats = np.zeros((3, 31, 10))
        checking = np.zeros((3, 31), dtype=int)
        days = np.zeros((3, 31, (b - a) // 86400))
        for delay in (0, 1):
            for label, tier, summary, hourly, n in model_outputs(trial, baseline, delay):
                k = groups.setdefault(label, len(groups))
                days[tier, k] = hourly.reshape(-1, 24).sum(1)
                checking[tier, k] = n
                stats[tier, k] = summary
                total += 1
        assert len(groups) == 31 and np.allclose(days.sum(2), stats[:, :, 0], atol=1.0e-6)
        collapsed += int(np.sum(stats[:, :, 6] >= 0))
        trials += 1
        with target.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(
                fp,
                key=name,
                start=a,
                end=b,
                version=trial.profile.version,
                days=days,
                stats=stats,
                hours=checking,
                labels=list(groups),
            )
        target.with_suffix(".part").replace(target)
    print(utc(a)[:7], price, total, collapsed, flush=True)
    return [trials, total, collapsed]


if __name__ == "__main__":
    work(options(), collect)
    records = {
        str(f.relative_to(RUN)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(RUN.glob("*/*.npz"))
    }
    atomic_json(
        RUN / "identity.json", dict(versions={k: v.version for k, v in profiles().items()}, hashes=records)
    )
    print(len(records), flush=True)
