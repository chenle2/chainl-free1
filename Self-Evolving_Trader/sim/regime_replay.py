from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import ExecutionCosts
from .regime_policy import RULES
from .strategy_replay import PRICE, allocate, hourly_targets, settle_hourly, settle_rate


TERMS = ("net", "drawdown", "fee", "funding", "orders", "gross", "failure", "adverse", "losers", "gains")
CONDITIONS = ("normal", "higher_cost", "later_information")
EXTRA_FEATURES = (
    "gross",
    "net",
    "concentration",
    "agreement",
    "dispersion_selection",
    "imbalance",
    "carry_cost",
    "book_risk",
)
EXTERNAL_GROUPS = ("basis", "interest", "accounts", "position_gap")


@dataclass(frozen=True)
class Sample:
    key: str
    version: str
    start: int
    end: int
    clock: np.ndarray
    known: np.ndarray
    duration: np.ndarray
    labels: tuple
    factors: np.ndarray
    states: np.ndarray
    changed: np.ndarray
    reward: np.ndarray
    stats: np.ndarray
    reference: np.ndarray
    delay: np.ndarray


def risk_metrics(path, capital):
    curve = np.r_[capital, capital + np.cumsum(path.hourly)]
    drawdown = (1 - curve / np.maximum.accumulate(curve)).max()
    return np.array(
        [
            path.hourly.sum(),
            drawdown,
            path.fee,
            path.funding,
            path.orders,
            path.gross / len(path.hourly),
            path.failure if path.failure < len(path.hourly) else -1,
            path.adverse,
            path.hourly[path.hourly < 0].sum(),
            path.hourly[path.hourly > 0].sum(),
        ]
    )


def predictors(signal, slots, positions):
    if len(positions) != len(slots):
        raise ValueError("市场时点与策略仓位数量不同")
    gross = abs(positions).sum(1)
    net = positions.sum(1)
    weights = positions / np.maximum(1.0e-9, gross[:, None])
    concentration = (weights**2).sum(1)
    direction = signal.regime[slots] % 3 - 1
    extra = np.column_stack(
        [
            gross,
            net,
            concentration,
            direction * net,
            (weights * signal.relative[slots]).sum(1),
            (weights * signal.imbalance[slots]).sum(1),
            (weights * signal.funding[slots]).sum(1),
            np.sqrt(((weights * signal.risk[slots]) ** 2).sum(1)),
        ]
    )
    names = (*signal.labels, *EXTRA_FEATURES, *(s + "_available" for s in EXTERNAL_GROUPS))
    matrix = np.column_stack([signal.matrix[slots], extra, signal.external[slots].astype(float)])
    if len(names) != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        raise ValueError("历史市场状态或仓位特征无效")
    return names, matrix


@dataclass(frozen=True)
class Experiment:
    profile: object
    market: object
    context: object
    observations: object
    higher: ExecutionCosts

    def propose(self, lag):
        if self.profile.group == PRICE:
            return hourly_targets(self.market, self.profile, lag)
        return allocate(self.market, self.context, self.observations, self.profile, lag)

    def run(self, target, selection, cost):
        if self.profile.group == PRICE:
            return settle_hourly(self.market, target, self.profile, selection, cost, self.profile.delay)
        return settle_rate(self.market, target, self.profile, selection, cost)

    def alternatives(self):
        args = self.profile
        regular = self.propose(args.lag())
        later = self.propose(args.lag() + 1)
        if not np.array_equal(regular.hours, later.hours) or not np.array_equal(
            regular.indices, later.indices
        ):
            raise ValueError("延迟实验改变了调仓时间")
        clock = regular.hours[regular.indices]
        end = int(regular.hours[-1]) + 3600
        duration = np.diff(np.r_[clock, end]) // 3600
        labels, matrix = predictors(self.context, regular.slots, regular.proposals[0])
        changed = np.max(abs(regular.proposals - regular.proposals[:1]), axis=2).T > 1.0e-9
        if regular.secondary is not None:
            changed |= np.max(abs(regular.secondary - regular.secondary[:1]), axis=2).T > 1.0e-9
        reward = np.empty((len(CONDITIONS), len(clock), len(RULES)))
        stats = np.empty((len(CONDITIONS), len(RULES), len(TERMS)))
        reference = np.zeros((len(CONDITIONS), len(regular.hours)))
        for condition, (target, cost) in enumerate(
            ((regular, args.cost), (regular, self.higher), (later, args.cost))
        ):
            for rule in range(len(RULES)):
                path = self.run(target, rule, cost)
                if rule == 0:
                    reference[condition] = path.hourly
                reward[condition, :, rule] = np.add.reduceat(path.hourly, target.indices)
                stats[condition, rule] = risk_metrics(path, args.capital)
        delay = np.empty((0, len(TERMS)))
        if args.group == PRICE:
            delay = np.stack(
                [
                    risk_metrics(settle_hourly(self.market, regular, args, 0, args.cost, t), args.capital)
                    for t in (0, 60, 180)
                ]
            )
        known = self.context.clock[regular.slots] + 3600
        states = self.context.regime[regular.slots]
        if (known >= clock).any() or not np.allclose(reward.sum(axis=1), stats[:, :, 0], atol=1.0e-7, rtol=0):
            raise ValueError("回放数据发生时间穿越或账目不平")
        return Sample(
            args.key,
            args.version,
            int(regular.hours[0]),
            end,
            clock,
            known,
            duration,
            labels,
            matrix,
            states,
            changed,
            reward,
            stats,
            reference,
            delay,
        )


def save_sample(folder, sample):
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / f"{sample.key}.npz"
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(
            file, **vars(sample), rules=[x.key for x in RULES], terms=TERMS, conditions=CONDITIONS
        )
    temp.replace(target)


def load_sample(file):
    with np.load(file, allow_pickle=False) as source:
        if (
            tuple(source["rules"]) != tuple(r.key for r in RULES)
            or tuple(source["terms"]) != TERMS
            or tuple(source["conditions"]) != CONDITIONS
        ):
            raise ValueError("历史回放与当前改动列表不同")
        return Sample(
            str(source["key"]),
            str(source["version"]),
            int(source["start"]),
            int(source["end"]),
            source["clock"],
            source["known"],
            source["duration"],
            tuple(map(str, source["labels"])),
            source["factors"],
            source["states"],
            source["changed"],
            source["reward"],
            source["stats"],
            source["reference"],
            source["delay"],
        )
