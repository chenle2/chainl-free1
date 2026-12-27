from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import replace
import numpy as np
from sim.refit import fit
from sim.rate_fit import month_edges
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.strategy_replay import PRICE
from sim.regime_replay import risk_metrics
from iteration_study import matched, profiles, LOC, STUDY
from discretion_trials import danger, flags, SCHEDULE
from roll_risk import Sample, update, POLICIES

ROOT = STUDY / "refit-legacy"
OUTPUT = STUDY / "classification"


def prepare(bounds):
    a, b = bounds
    key = utc(a)[:7]
    output = ROOT / (key + ".json")
    if not output.is_file():
        model = fit(LOC, "slow", a - 86400, profiles()["original.hour-v7"].model["continuation"])
        assert timestamp(model["fit_end"]) <= a - 86400
        frozen(output, dict(start=a, end=b, model=model))
    record = read(output)
    assert a == record["start"] and b == record["end"]
    members = record["model"]["spec"]["members"]
    print(key, "earlier", len(members), flush=True)
    summaries = 0
    for trial in matched(a, b, True):
        uid = trial.profile.key
        if uid == "original.hour-v1":
            continue
        model = trial.profile.model
        model = dict(model, spec=dict(model["spec"], members=members), fit_end=record["model"]["fit_end"])
        trial = replace(trial, profile=replace(trial.profile, model=model))
        outputs = ROOT / (key + "-" + uid + ".npz")
        cases = np.zeros((3, 31, (b - a) // 86400))
        metrics = np.zeros((3, 31, 10))
        frequency = np.zeros((3, 31), dtype=int)
        menus = {}
        controls = []
        for lag in (1, 2):
            base = trial.propose(lag)
            direction = base.proposals[0]
            alternate = base.secondary[0]
            ctx = trial.context
            issue = danger(ctx, base.slots, direction)
            special = danger(ctx, base.slots, alternate)
            ref = base.hours % 21600 == 0
            choices = [("原策略", np.zeros_like(direction, bool), np.zeros_like(alternate, bool))]
            for label, problem in issue.items():
                for mode in SCHEDULE:
                    choices.append(
                        (
                            label + " / " + mode,
                            flags(problem & (abs(direction) > 0.04), ref, mode),
                            flags(special[label] & (abs(alternate) > 0.04), ref, mode),
                        )
                    )
            for rule, warn, condition in choices:
                j = menus.setdefault(rule, len(menus))
                regular = np.where(warn, direction * 0.5, direction)
                other = np.where(condition, alternate * 0.5, alternate)
                plan = replace(base, proposals=regular[None], secondary=other[None])
                for idx, cost in (
                    [(0, trial.profile.cost), (1, trial.higher)] if lag == 1 else [(2, trial.profile.cost)]
                ):
                    result = trial.run(plan, 0, cost)
                    metrics[idx, j] = risk_metrics(result, 10000.0)
                    cases[idx, j] = result.hourly.reshape(-1, 24).sum(1)
                    frequency[idx, j] = np.sum(np.any(warn, axis=1))
                    if idx == 0 and uid == "original.hour-v7" and j in (0, 22, 23, 24):
                        controls.append((j, regular, other, base.prepared.limits, base.prepared.trigger))
        if uid == "original.hour-v7":
            with (ROOT / ("orders-" + key + ".npz")).open("wb") as handle:
                np.savez_compressed(
                    handle,
                    ids=[x[0] for x in controls],
                    regular=np.stack([x[1] for x in controls]),
                    alternate=np.stack([x[2] for x in controls]),
                    gates=controls[0][3],
                    trigger=controls[0][4],
                )
        assert len(menus) == 31 and (metrics[:, :, 6] < 0).all()
        with outputs.with_suffix(".tmp").open("wb") as handle:
            np.savez_compressed(
                handle, first=a, end=b, labels=list(menus), days=cases, triggered=frequency, results=metrics
            )
        outputs.with_suffix(".tmp").replace(outputs)
        summaries += int(metrics.shape[0] * metrics.shape[1])
    print(key, summaries, flush=True)
    return summaries


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    calendar = month_edges(timestamp("2026-01-01"), timestamp("2026-12-25"))
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn")) as pool:
        result = list(pool.map(prepare, calendar))
    rows = []
    for uid, item in profiles().items():
        if item.group != PRICE or uid == "original.hour-v1":
            continue
        data = []
        for a, b in calendar:
            with np.load(ROOT / (utc(a)[:7] + "-" + uid + ".npz")) as src:
                sample = Sample(a, b, tuple(src["labels"]), src["days"], src["triggered"], src["results"])
            data.append(sample)
        for i in range(4, len(data)):
            current = data[i]
            rules, cutoff, major, errors, terms, n = update(data[:i], current.first)
            for method, chosen in zip(POLICIES, rules):
                for tier, label in enumerate(("正常", "成本升高", "信息滞后")):
                    record = current.results[tier, chosen]
                    rows.append(
                        [
                            uid,
                            utc(current.first),
                            utc(cutoff),
                            method,
                            current.labels[chosen],
                            label,
                            (current.end - current.first) // 3600,
                            record[0],
                            record[1],
                            record[2],
                            record[3],
                            record[4],
                            current.triggered[tier, chosen],
                        ]
                    )
    write_csv(
        OUTPUT / "legacy-update.csv",
        [
            "账户",
            "模拟开始 UTC",
            "训练截至 UTC",
            "改动选择",
            "规则",
            "场景",
            "时长",
            "收益",
            "回撤",
            "费用",
            "资金费",
            "成交笔数",
            "目标调整小时数",
        ],
        rows,
    )
    print(len(result), sum(result), len(rows))


if __name__ == "__main__":
    main()
