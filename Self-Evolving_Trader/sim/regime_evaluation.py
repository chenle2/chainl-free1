from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np

from .regime_learning import VERSIONS, Learning, dispatch, fit
from .regime_policy import RULES
from .regime_replay import CONDITIONS, TERMS, risk_metrics


@dataclass(frozen=True)
class Acceptance:
    minimum_months: int
    majority: float
    drawdown_delta: float
    lower_bound: float
    maximum_share: float
    live_hours: int
    revert_drawdown: float
    revert_rate: float


@dataclass(frozen=True)
class Protocol:
    learning: Learning
    acceptance: Acceptance
    switching_cost: float
    horizon: int

    def signature(self):
        definition = dict(
            parameters=asdict(self),
            models=VERSIONS,
            conditions=CONDITIONS,
            rules=[vars(rule) for rule in RULES],
            terms=TERMS,
        )
        return hashlib.sha256(json.dumps(definition, sort_keys=True, allow_nan=False).encode()).hexdigest()


def forward_sample(trial, prior, sample, plan):
    learning = fit(prior, sample.start, plan.learning)
    if learning is None:
        raise ValueError("滚动训练所需的历史不足")
    if (
        trial.profile.key != sample.key
        or trial.profile.version != learning.version
        or learning.name != sample.key
    ):
        raise ValueError("滚动训练与评估的基准不同")
    normal = trial.propose(trial.profile.lag())
    late = trial.propose(trial.profile.lag() + 1)
    if not np.array_equal(normal.hours[normal.indices], sample.clock):
        raise ValueError("调仓日历与已冻结的单项回放不一致")
    modes = dispatch(learning, trial.context, normal, plan.learning, plan.switching_cost)
    delayed = dispatch(learning, trial.context, late, plan.learning, plan.switching_cost)
    conditions = (
        (normal, modes, trial.profile.cost),
        (normal, modes, trial.higher),
        (late, delayed, trial.profile.cost),
    )
    pnl = np.empty((len(conditions), len(modes), len(normal.hours)))
    stats = np.empty((len(conditions), len(modes), len(TERMS)))
    for tier, (proposal, choices, cost) in enumerate(conditions):
        for version, rules in enumerate(choices):
            path = trial.run(proposal, rules, cost)
            pnl[tier, version] = path.hourly
            stats[tier, version] = risk_metrics(path, trial.profile.capital)
            if np.all(rules == rules[0]):
                recorded = sample.stats[tier, rules[0]]
                if not np.allclose(stats[tier, version], recorded, rtol=0, atol=1.0e-6):
                    raise ValueError("单项改动复算结果不同")
    if not np.allclose(pnl[:, 0], sample.reference, rtol=0, atol=1.0e-7):
        raise ValueError("原策略逐小时复算结果不同")
    return dict(
        pnl=pnl,
        stats=stats,
        chosen=modes,
        delayed=delayed,
        states=sample.states,
        at=learning.at,
        through=learning.through,
        first=learning.start,
        clock=sample.clock,
        known=sample.known,
        duration=sample.duration,
        training=learning.samples,
        days=learning.blocks,
        support=learning.support,
        availability=learning.availability,
        active=learning.active,
        status=learning.evidence,
        raw=learning.raw,
        error=learning.error,
        stressed=learning.moments,
        exposure=sample.changed,
        uid=learning.name,
        version=learning.version,
        protocol=plan.signature(),
    )


def validate_folder(folder, trial, prior, sample, protocol):
    result = forward_sample(trial, prior, sample, protocol)
    folder.mkdir(parents=True, exist_ok=True)
    end = folder / (sample.key + ".npz")
    temp = end.with_suffix(".tmp")
    with temp.open("wb") as output:
        np.savez_compressed(output, **result)
    temp.replace(end)
    return result


def protocol(parameters):
    return Protocol(
        Learning(**parameters["learning"]),
        Acceptance(**parameters["acceptance"]),
        parameters["switching_cost"],
        parameters["horizon"],
    )
