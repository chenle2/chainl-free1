from pathlib import Path
from collections import defaultdict
import time
import hashlib
import numpy as np
from iteration_study import BUNDLE, STUDY, profiles
from iteration_walk import STAGE
from sim.regime_learning import summarize
from sim.strategy_replay import PRICE
from sim.market_state import STATES
from sim.group_ledger import read, frozen
from sim.basket import timestamp, utc


def table():
    result = {}
    versions = read(STUDY / "identity.json")
    for key, item in profiles().items():
        folder = sorted(BUNDLE.glob("2026-*/" + key + ".npz"))
        assert len(folder) == 12
        x = []
        for file in folder:
            assert (
                versions["archives"][str(file.relative_to(BUNDLE))]
                == hashlib.sha256(file.read_bytes()).hexdigest()
            )
            with np.load(file, allow_pickle=False) as data:
                assert data["version"] == item.version
                x.append((data["clock"], data["states"], data["duration"], data["reward"][:, :, 0].T))
        stamp, state, duration, values = [np.concatenate(z, axis=0) for z in zip(*x)]
        assert stamp[-1] + 3600 * duration[-1] == timestamp("2026-12-25")
        assert (np.diff(stamp) > 0).all()
        group = stamp // 604800
        w = np.ones_like(duration, dtype=float)
        mu, sigma, n = summarize(values, duration, group, w)
        terms = []
        for number, name in enumerate(STATES):
            mask = state == number
            count = int(duration[mask].sum())
            if count == 0:
                raise ValueError("状态样本为空")
            mean, error, blocks = summarize(values[mask], duration[mask], group[mask], w[mask])
            share = count / (count + 90 * 24) * min(1.0, blocks / 30)
            rate = mean * share + (1.0 - share) * mu
            penalty = error * share + (1.0 - share) * sigma
            rank = float(np.mean(rate) - 0.65 * penalty[0])
            terms.append(
                dict(
                    hours=count,
                    blocks=blocks,
                    decisions=int(mask.sum()),
                    regime=name,
                    score=rank,
                    shrunk=float(rate[0]),
                    raw=float(mean[0]),
                    error=float(error[0]),
                    stress=float(mean[1]),
                    later=float(mean[2]),
                    baseline=float(mu[0]),
                    rising=float(np.mean(values[mask, 0] > 0)),
                )
            )
        result[key] = dict(
            version=item.version, group="price" if item.group == PRICE else "liquid", terms=terms
        )
    return result


if __name__ == "__main__":
    output = Path("evaluations/live/regimes")
    scores = table()
    target = output / "suitability.json"
    frozen(
        target,
        dict(
            source=hashlib.sha256((STUDY / "identity.json").read_bytes()).hexdigest(),
            first=timestamp("2026-01-01"),
            end=timestamp("2026-12-25"),
            rows=scores,
        ),
    )
    print(len(scores), hashlib.sha256(target.read_bytes()).hexdigest())
    for group in ("liquid", "price"):
        primary = sorted(
            [
                (s["terms"][1]["score"], k, s["terms"][1]["raw"])
                for k, s in scores.items()
                if s["group"] == group
            ],
            reverse=True,
        )
        print(group, primary[:3])
