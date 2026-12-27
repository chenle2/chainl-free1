from __future__ import annotations
import numpy as np
from pressure_earlier_history import BANK, FEEDS, TRIAL, prepare, match_baseline, run_year
from pressure_attribution import review
from pressure_close_ledger import detailed


def verify():
    coverage, bounds = prepare()
    assert len(coverage) == 24 and len(bounds) == 5 and len(TRIAL) == 14
    ref = FEEDS[bounds[0]]
    checks = match_baseline()
    assert len(checks) == 24 and np.max(abs(np.asarray(checks)[:, 4:].astype(float))) < 1.0e-5
    for phase in range(6):
        active = np.arange(len(ref.clock)) % 6 == phase
        stats, hour, _, details = run_year(
            ref,
            TRIAL[0, 0],
            active,
            180,
            [1.0e4, 1.0e4, 0, 7.5, 2.0, 4.0, 0.05, 0.005],
            True,
            1,
            2,
            BANK[180, 0.05],
        )
        book = review(ref, details, phase, 6, (2.0, 7.5))
        roles = detailed(ref, details, book["exits"])
        np.testing.assert_allclose(hour, book["hourly"][:, 1], atol=1.0e-6, rtol=0.0)
        print("基准", phase, stats[:6], len(hour), len(roles), flush=True)


if __name__ == "__main__":
    verify()
