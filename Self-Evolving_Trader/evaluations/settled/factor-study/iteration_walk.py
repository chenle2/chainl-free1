from __future__ import annotations

from pathlib import Path
import json, hashlib
from dataclasses import asdict
import numpy as np

from iteration_study import (
    BUNDLE,
    STUDY,
    PRICE_START,
    read,
    utc,
    timestamp,
    options,
    profiles,
    work,
    matched,
    path_for,
    load_sample,
)
from sim.regime_evaluation import protocol, validate_folder
from microstructure.watch import atomic_json

RULE = protocol(
    {
        "learning": {
            "months": 18,
            "minimum_months": 4,
            "embargo": 24,
            "ridge": 1.5,
            "minimum_blocks": 8,
            "scale": 75,
            "penalty": 0.75,
            "minimum_days": 12,
            "coefficient": 0.35,
            "decay_days": 140,
            "stress_weight": 0.2,
            "lag_weight": 0.2,
        },
        "acceptance": {
            "minimum_months": 6,
            "majority": 0.55,
            "drawdown_delta": 0.02,
            "lower_bound": 0,
            "maximum_share": 0.5,
            "live_hours": 168,
            "revert_drawdown": 0.03,
            "revert_rate": 0,
        },
        "switching_cost": 5,
        "horizon": 6,
    }
)
STAGE = STUDY / ("walk-" + RULE.signature()[:12])
SOURCES = read(STUDY / "identity.json")


def checked(file):
    checksum = hashlib.sha256(file.read_bytes()).hexdigest()
    if checksum != SOURCES["archives"][str(file.relative_to(BUNDLE))]:
        raise ValueError("研究样本已变化")
    return load_sample(file)


def validate(phase):
    a, b, price, repeat = phase
    if a < timestamp("2026-05-01" if price else "2023-05-01"):
        return [0, 0, 0]
    processed = 0
    changed = 0
    warnings = 0
    folder = STAGE / utc(a)[:7]
    for trial in matched(a, b, price):
        key = trial.profile.key
        file = key + ".npz"
        if (folder / file).exists() and not repeat:
            with np.load(folder / file, allow_pickle=False) as check:
                assert check["protocol"] == RULE.signature() and check["version"] == trial.profile.version
            continue
        current = checked(path_for(a) / file)
        earlier = [p for p in sorted(BUNDLE.glob("*/" + file)) if p.parent.name < utc(a)[:7]]
        history = [checked(p) for p in earlier[-RULE.learning.months :]]
        assert current.start == a and current.end == b and history[-1].end == a
        assert history[0].start >= PRICE_START or not price
        result = validate_folder(folder, trial, history, current, RULE)
        processed += 1
        changed += int(np.sum(result["chosen"][1:] != 0))
        warnings += int(np.sum(result["stats"][:, :, 6] >= 0))
    print(utc(a)[:7], price, processed, changed, warnings, flush=True)
    return [processed, changed, warnings]


def same(path, record):
    if path.exists():
        assert read(path) == record
    else:
        atomic_json(path, record)


if __name__ == "__main__":
    args = options()
    versions = {k: v.version for k, v in profiles().items()}
    assert SOURCES["versions"] == versions
    STAGE.mkdir(exist_ok=True)
    same(
        STAGE / "definition.json",
        dict(
            signature=RULE.signature(),
            parameters=asdict(RULE),
            versions=versions,
            source=hashlib.sha256((STUDY / "identity.json").read_bytes()).hexdigest(),
        ),
    )
    print(STAGE, len(versions), flush=True)
    work(args, validate)
    hashes = {
        str(p.relative_to(STAGE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(STAGE.glob("*/*.npz"))
    }
    atomic_json(STAGE / "hashes.json", hashes)
    print(len(hashes), flush=True)
