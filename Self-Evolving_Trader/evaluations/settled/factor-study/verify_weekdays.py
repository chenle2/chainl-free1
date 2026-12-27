from __future__ import annotations
import numpy as np, csv
from dataclasses import replace
from weekday_check import (
    FOLDER,
    sample_month,
    FEES,
    SPAN,
    execute,
    signals,
    factors,
    RULE,
    month_edges,
    shift,
    write_csv,
    utc,
    timestamp,
)
from sim.rate_fit import sample
from sim.regime_observation import digest
from sim.group_ledger import frozen
from earlier_model import verify
from tape_correction import selected
from minute_table import OUT


def strength(trailing):
    returns = np.concatenate([v for _, v in trailing], axis=2)[:, :, :-24]
    stamps = np.concatenate([v for v, _ in trailing])[:-24]
    income = np.einsum("k,nks->ns", [0.6, 0.2, 0.2], returns)
    groups = (stamps // 86400 + 3) % 7
    summary = np.stack([income[:, groups == j].mean(1) for j in range(7)], axis=1)
    return summary, int(stamps[-1]) + 3600


def recompute(market, raw):
    bars = market.view.panel
    results = np.zeros((SPAN, 3, len(bars.time) - market.initial))
    for phase in range(SPAN):
        first = market.initial + phase
        false = np.zeros(len(bars.time[first::SPAN]), bool)
        for j, lag in [(0, 1), (1, 1), (2, 2)]:
            prices, scheduled = shift(raw, first, lag, SPAN, false, None)
            record, pnl = execute(market, prices, first, lag, scheduled, 10000.0, FEES[j], True, SPAN)
            assert record[6] < 0
            results[phase, j] = pnl
    return results


def main():
    auth = verify()
    with (FOLDER / "selection.csv").open(encoding="utf-8-sig") as f:
        old = {(r[0], int(r[1])): r for r in list(csv.reader(f))[1:]}
    past = []
    future = []
    metrics = []
    effect = []
    for left, right in month_edges(timestamp("2022-01-01"), timestamp("2026-12-25")):
        stamp = utc(left)[:7]
        year = int(stamp[:4])
        with np.load(FOLDER / f"{stamp}.npz", allow_pickle=False) as z:
            periods, values = z["calendar"], z["positions"]
        if len(past) >= 12:
            prior, stop = strength(past[-12:])
            current, stop2 = strength(future[-12:])
            assert stop == stop2 == left - 24 * 3600
            a, b = prior.mean(axis=0).argmin(), current.mean(axis=0).argmin()
            for phase in range(48):
                row = old[stamp, phase]
                assert utc(stop) == row[2] and int(row[3]) == prior[phase].argmin() and int(row[5]) == a
                np.testing.assert_allclose(np.array(row[6:], float), prior[phase], atol=1.0e-9)
                metrics.append(
                    [
                        stamp,
                        phase,
                        utc(stop),
                        int(row[3]),
                        int(row[5]),
                        current[phase].argmin(),
                        b,
                        *current[phase],
                    ]
                )
        adjusted = values
        if year in (2023, 2024):
            _, market, raw = sample_month((left, right))
            fixed, begin = sample(selected()[year], "20", left, right)
            assert begin == market.initial and fixed.panel.symbols == market.view.panel.symbols
            if any(
                not np.array_equal(getattr(fixed.panel, k), getattr(market.view.panel, k))
                for k in ["open", "close", "high", "low", "volume", "buy"]
            ):
                reference = recompute(market, raw)
                np.testing.assert_allclose(reference, values, rtol=0.0, atol=1.0e-8)
                adjusted = recompute(replace(market, view=fixed), signals(factors(fixed.panel), RULE))
                diff = abs(adjusted - values)
                effect.append([stamp, int((diff > 1.0e-8).sum()), float(diff.max()), float(diff.sum())])
        past.append((periods, values))
        future.append((periods, adjusted))
    file = OUT / "weekday/chronological-weekdays.csv"
    diff = OUT / "weekday/chronological-effects.csv"
    write_csv(
        file,
        ["月", "启动", "截止", "原单独", "原共同", "新单独", "新共同", *[f"日{j}" for j in range(7)]],
        metrics,
    )
    write_csv(diff, ["月", "收益变化数", "最大变化", "总绝对变化"], effect)
    frozen(
        OUT / "weekday/chronological.json",
        dict(
            markets=auth, prior=digest(FOLDER / "selection.csv"), weekdays=digest(file), effects=digest(diff)
        ),
    )
    print(len(metrics), len(effect), sum(r[3] != r[5] for r in metrics), sum(r[4] != r[6] for r in metrics))


if __name__ == "__main__":
    main()
