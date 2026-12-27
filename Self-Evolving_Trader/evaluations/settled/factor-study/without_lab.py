from __future__ import annotations
from pathlib import Path
import numpy as np
from assemble import ROOT, POOLS
from sim.basket import timestamp
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.direction_model import train
from sim.rate_learning import build
from sim.rate_fit import sample
from sim.predicted import forecasts

BASE = Path("evaluations/without-lab")
ORIGIN = POOLS[2026]
POOL = BASE / "universe"
TRAIN = BASE / "predictions"
SOURCES = {**POOLS, 2026: POOL}
META = ROOT / "iteration/without-lab"
MODELS = ROOT / "models"
FIRST = timestamp("2025-01-01")
END = timestamp("2026-12-25")
ASSET = "LABUSDT"
LOOK = Path("evaluations/rate-ml")
NAMES = (
    "adaptive-6h-direction-first-selloff-momentum",
    "relative-adaptive-6h-direction-first-selloff-momentum",
)
ALL = tuple(prefix + n for n in NAMES for prefix in ("", "confirm-"))


def universe():
    POOL.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    market = read(ORIGIN / "pool.json")
    moved = {}
    for spec in market["cohorts"]:
        names = spec["symbols"]
        assert timestamp(spec["source_end"]) < timestamp(spec["asof"])
        if ASSET not in names[:20]:
            continue
        assert len(names) > 20
        parent = list(names)
        spec["symbols"] = [s for s in names if s != ASSET]
        assert spec["symbols"][:20] == [n for n in parent[:21] if n != ASSET]
        moved[spec["asof"]] = dict(
            input_end=spec["source_end"], old_rank=parent.index(ASSET) + 1, entrant=parent[20]
        )
    assert len(moved) == 3
    frozen(POOL / "pool.json", market)
    hashes = {"pool": digest(ORIGIN / "pool.json"), "control": digest(POOL / "pool.json")}
    for item in ("bars.json", "panel.npz"):
        target = POOL / item
        if not target.exists():
            target.symlink_to((ORIGIN / item).resolve(strict=True))
        assert target.resolve() == (ORIGIN / item).resolve()
        hashes[item] = digest(target)
    names = {name: digest(MODELS / name / "model.json") for name in ALL}
    frozen(
        META / "changes.json",
        dict(asset=ASSET, months=moved, sources=hashes, strategies=names, start=FIRST, end=END),
    )
    print(moved, flush=True)


def refit():
    cfg = read(LOOK / "learning.json")
    assert cfg["history"] == 12 and cfg["lag"] == 1 and cfg["embargo"] == 24 and timestamp(cfg["end"]) == END
    source = read(MODELS / ALL[0] / "model.json")
    spec = train(SOURCES, FIRST, END, source["direction"]["config"])
    assert len(spec["months"]) == 12
    for name in ALL:
        original = read(MODELS / name / "model.json")
        old = original["direction"]
        assert old["config"] == spec["config"]
        for month, val in list(spec["months"].items())[:5]:
            ref = old["months"][month]
            assert val["symbols"] == ref["symbols"] and val["end"] == ref["end"]
            np.testing.assert_allclose(val["beta"], ref["beta"], atol=1e-8)
        original["direction"] = dict(old, months=spec["months"])
        frozen(BASE / "models" / name / "model.json", original)
    build(
        SOURCES,
        TRAIN,
        FIRST,
        END,
        cfg["horizons"],
        cfg["history"],
        cfg["principal"],
        cfg["sample_step"],
        cfg["penalty"],
        cfg["iterations"],
    )
    checks = []
    for month in range(1, 13):
        tag = f"2026-{month:02}"
        start = timestamp(tag + "-01")
        stop = timestamp(f"2026-{month + 1:02}-01") if month < 12 else END
        v, i = sample(POOL, "20", start, stop)
        assert ASSET not in v.panel.symbols
        signals = forecasts(TRAIN, tag, v.panel, i)
        if month <= 5:
            prior = forecasts(LOOK, tag, v.panel, i)
            for name, row in signals.items():
                np.testing.assert_allclose(row, prior[name], rtol=0, atol=1.0e-6)
        checks.append(
            dict(
                month=tag,
                symbols=v.panel.symbols,
                training=spec["months"][tag]["end"],
                forecasts={str(h): digest(TRAIN / f"{tag}-{h}.npz") for h in cfg["horizons"]},
            )
        )
    frozen(META / "checks.json", [dict(item, symbols=list(item["symbols"])) for item in checks])
    print("月度预测", len(checks), digest(META / "checks.json"))


if __name__ == "__main__":
    universe()
    refit()
