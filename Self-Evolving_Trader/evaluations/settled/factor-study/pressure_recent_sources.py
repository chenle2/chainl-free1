from __future__ import annotations
import zlib
from contextlib import closing
from pathlib import Path
import sys
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read
from sim.basket import timestamp, readonly
from sim.net_rate import signals, factors
from sim.direction_model import scored
from sim.validate_accounts import TradingMonth
from sim.portfolio_policy import bear_portfolio
from sim.ridge_signal import fitted_inputs
from sim.position_signals import summarize
from sim.position_overlay import PositionInputs
from sim.entry_filter import candidate, FlowHistory, select_month
from reserved_factors import GROUP, allocation
from pressure_audit import HOME
from pressure_forward_market import EARLIEST, SIGNAL, NAMES, PRIMARY, EXTRA, history
from pressure_forward_account import verify_signal
from pressure_cash_signal import check
from pressure_now import rawproof, BEGIN as EARLY
from pressure_inputs import load_data
from pressure_spreads import tables
from pressure_minute_prices import OUTPUT
from fresh_trial import (
    START as FORWARD,
    END as PREVIOUS,
    ANCHOR,
    OBS,
    DB,
    D,
    prior,
    REFERENCE,
    DEST as BASIS,
    coverage,
    adjusted,
    source_view,
)
from microstructure.position_rest import align

DEST = HOME / "recent-replay-96"
SPEC = DEST.with_suffix(".json")
KEY = "4feb5f3776ff954b73f58e45cc7960d14989a6a84161706ff4506385235692fb"
PLAN = read(SPEC)["design"]
BEGIN = PLAN["起点"]
STOP = PLAN["截止"]
LIMIT = timestamp("2026-12-26")
HOUR = 3600
TRIGGERS = [*range(FORWARD, PREVIOUS, HOUR), *range(EARLY, STOP + HOUR, HOUR)]


def safe_inputs(state):
    assert digest(SPEC) == KEY and all(digest(Path(f)) == v for f, v in read(SPEC)["inputs"].items())
    assert STOP - BEGIN == 69 * HOUR and STOP in TRIGGERS
    recorded = read(BASIS / "trial.json")
    assert tuple(recorded["symbols"]) == NAMES
    params = prior(BASIS, REFERENCE)
    assert timestamp(params["direction"]["months"]["2026-12"]["end"]) < BEGIN
    panel, reference = source_view(state, recorded, STOP)
    source = load_data(2026, 0, True)
    a, b = source.spans[-1]
    p = panel.panel
    assert tuple(p.symbols) == tuple(source.symbols[a]) == NAMES
    assert source.clock[b - 1] + 3600 == BEGIN
    left = int(p.time.searchsorted(source.clock[a]))
    n = b - a
    np.testing.assert_array_equal(source.clock[a:b], p.time[left : left + n])
    for item, code in [(p.open, 0), (p.close, 1), (p.funding, 2)]:
        np.testing.assert_allclose(source.hour[a:b, :, code], item[left : left + n], atol=1.0e-9, rtol=0.0)
    now = np.stack([panel.step, panel.minimum, panel.min_amount])
    candles = np.broadcast_to(p.ticks, p.close.shape)
    assert np.all(candles[-80:] == candles[-1])
    dist = np.count_nonzero(abs(now - source.lot[-1]) > 1.0e-9)
    print("重叠小时与数量规则差异", n, dist, flush=True)
    return params, panel, reference, source


def position_data(times):
    data = np.full((len(times), 20, 6), np.nan)
    revisions = []
    late = np.zeros(len(times), dtype=int)
    for archive, left, right in [(DB, timestamp("2026-12-23"), BEGIN), (D / "sample.sqlite3", BEGIN, LIMIT)]:
        with closing(readonly(archive)) as db:
            for j, name in enumerate(NAMES):
                for day, payload in db.execute(
                    'select day,samples from readings where symbol=? and day>=? and day<? and digest!="" order by day',
                    (name, left, right),
                ):
                    row = np.frombuffer(zlib.decompress(payload), dtype="<f4").reshape(288, 6)
                    levels, _ = summarize(row)
                    for h in range(24):
                        current = day + h * HOUR
                        if current < times[0] or current > times[-1]:
                            continue
                        idx = (current - times[0]) // HOUR
                        assert times[idx] == current
                        data[idx, j] = levels[h]
    for t in TRIGGERS:
        base = OBS / str(t)
        meta = read(base / "issued.json")
        assert meta["time"] == t and meta["issued_ms"] < t * 1000
        for j, name in enumerate(NAMES):
            path = base / (name + ".json")
            assert digest(path) == meta["sha256"][path.name]
            item = read(path)
            assert item["until"] == t - HOUR and item["asof_ms"] <= meta["issued_ms"]
            values = align(item["position"], item["first"], item["until"])
            blocks = values.reshape(-1, 12, 6)
            good = np.isfinite(blocks) & (blocks > 0.0)
            counts = good.sum(1)
            curve = np.log(np.where(good, blocks, 1.0)).sum(1) / np.maximum(counts, 1)
            curve[counts < 8] = np.nan
            for i, row in enumerate(curve):
                hour = item["first"] + i * HOUR
                if hour < LIMIT or hour > times[-1]:
                    continue
                h = (hour - times[0]) // HOUR
                assert times[h] == hour
                old = data[h, j]
                valid = np.isfinite(row)
                matches = valid & np.isfinite(old)
                if np.any(abs(old[matches] - row[matches]) > 1.0e-8):
                    revisions.append([name, hour, t, float(abs(old[matches] - row[matches]).max())])
                missing = valid & ~np.isfinite(old)
                if missing.any():
                    late[h] = max(late[h], meta["issued_ms"])
                old[missing] = row[missing]
    assert np.isfinite(data[:, :, [0, 2, 3, 4]]).all()
    return data, revisions, late


def directions(pairs, view, btc, rule, clock):
    p = view.panel
    opening = int(np.searchsorted(p.time, ANCHOR))
    assert int(p.time[opening]) == ANCHOR
    inputs = factors(p)
    standard, proposed = adjusted(view, pairs)
    np.testing.assert_array_equal(signals(inputs, rule["neutral"]), standard)
    month = TradingMonth(
        ANCHOR,
        int(clock[-1]),
        view,
        opening,
        {GROUP: scored(p, rule, ANCHOR, 1)},
        {},
        fitted_inputs(p, rule["regressor"]),
        {GROUP: btc},
        {GROUP: bear_portfolio(inputs, rule["market_cycle"])},
        {GROUP: standard},
        {},
    )
    answers = np.empty((len(clock), 20))
    for phase in range(6):
        raw, newer = [allocation(month, proposed, phase, j, 1)[1] for j in (0, 1)]
        for k in np.flatnonzero(((clock - ANCHOR) // HOUR) % 6 == phase):
            idx = (clock[k] - p.time[0]) // HOUR - 2
            assert p.time[idx] == clock[k] - 7200
            broad = np.mean(p.close[idx] > p.close[idx - 24])
            btc_id = p.symbols.index("BTCUSDT")
            reduce = (
                broad >= 0.8
                and p.close[idx, btc_id] > p.close[idx - 168, btc_id]
                and newer[idx].sum() < -0.05
            )
            answers[k] = 0.5 * (raw[idx] + newer[idx]) if reduce else newer[idx]
    return answers


def cash_ready(view, market, axis):
    p = view.panel
    current = np.full((len(axis), 20, 2), np.nan)
    original = tables(market)[2][-1]
    a, b = market.spans[-1]
    offset = int(market.clock[a]) - 170 * HOUR
    stamps = offset + np.arange(168 + b - a) * HOUR
    mask = (stamps >= axis[0]) & (stamps <= axis[-1])
    assert np.array_equal(stamps[mask], axis[: mask.sum()])
    current[: mask.sum()] = original[: len(stamps), :, 4:6][mask]
    overlaps = 0
    revisions = 0
    arrival = np.zeros(len(axis), dtype=int)
    for t in range(EARLY + HOUR, STOP + 1, HOUR):
        last = (t - p.time[0]) // HOUR - 1
        earliest = last - 168
        stamps = p.time[earliest:last]
        amount, proof = check(t, p.close[earliest:last])
        assert stamps[-1] == t - 2 * HOUR
        buy = np.full_like(amount, np.nan)
        for j, s in enumerate(NAMES):
            book = read(EXTRA / "observations" / str(t) / (s + ".json"))
            if not book["available"]:
                continue
            buy[:, j] = np.where(
                np.isfinite(amount[:, j]), np.array([float(k[10]) for k in book["klines"]]), np.nan
            )
        fresh = np.stack((amount, buy), axis=2)
        point = (stamps - axis[0]) // HOUR
        assert np.array_equal(axis[point], stamps)
        prior = current[point]
        matched = np.isfinite(prior) & np.isfinite(fresh)
        overlaps += int(matched.sum())
        conflicts = matched & ~np.isclose(prior, fresh, atol=0.001, rtol=1.0e-8)
        revisions += int(conflicts.sum())
        valid = np.isfinite(fresh) & ~np.isfinite(prior)
        prior[valid] = fresh[valid]
        current[point] = prior
        has = valid.any((1, 2))
        arrival[point[has]] = np.maximum(arrival[point[has]], proof["received"])
    assert np.array_equal(np.isnan(current[:, :, 0]), np.isnan(current[:, :, 1]))
    print("现货重叠与调整", overlaps, revisions, np.isfinite(current[:, :, 0]).sum(1).min(), flush=True)
    return current, arrival, overlaps, revisions


def minute_series(data, p):
    file = OUTPUT / "2026-0.npy"
    assert digest(file) == read(OUTPUT / "register.json")["files"][file.name]
    old = np.load(file, mmap_mode="r", allow_pickle=False)
    overlap = (BEGIN - EARLIEST) // HOUR
    first = history(SIGNAL).reshape(-1, 60, 20, 8)
    np.testing.assert_array_equal(first[:overlap, :, :, 3:], old[-overlap:, :, :, :])
    observed = np.concatenate(
        [first[overlap:], *[history(t)[None, :, :, :] for t in range(SIGNAL + HOUR, STOP + HOUR, HOUR)]]
    )
    assert observed.shape == (69, 60, 20, 8)
    idx = int(np.searchsorted(p.time, BEGIN))
    assert p.time[idx] == BEGIN
    np.testing.assert_allclose(observed[:-1, 0, :, 0], p.open[idx:], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(observed[:-1, -1, :, 3], p.close[idx:], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(observed[:-1, :, :, 4:6].sum((1, 3)), p.volume[idx:], atol=1.0e-5, rtol=1.0e-8)
    history_qty = np.concatenate([old[-169:, :, :, 1:3], observed[:, :, :, 4:6]])
    np.testing.assert_allclose(history_qty[:-1].sum((1, 3)), p.volume[idx - 169 :], atol=1.0e-5, rtol=1.0e-8)
    assert int(data.clock[-1]) + HOUR == BEGIN
    return observed, history_qty


def decide(view, w, positions, cash, count):
    p = view.panel
    times = np.arange(BEGIN - 5 * HOUR, BEGIN - 5 * HOUR + count * HOUR, HOUR)
    until = int(np.searchsorted(p.time, times[-1] - HOUR))
    axis = p.time[:until]
    assert axis[-1] + 2 * HOUR == times[-1]
    loc = positions[24 : 24 + count]
    inputs = PositionInputs(
        times, w[:count], axis, p.close[:until], view.live[:until], loc[:, :, 3], loc[:, :, 2], loc[:, :, 4]
    )
    first = until - count - 168
    volumes = FlowHistory(
        axis[first:],
        p.volume[first:until],
        p.buy[first:until],
        cash[: count + 168, :, 0],
        cash[: count + 168, :, 1],
    )
    return select_month(inputs, volumes, candidate())


def collect(state):
    model, view, btc, stored = safe_inputs(state)
    p = view.panel
    clock = np.arange(BEGIN - 5 * HOUR, STOP + HOUR, HOUR)
    interest_clock = np.arange(clock[0] - 26 * HOUR, clock[-1] - HOUR, HOUR)
    observations, changes, late = position_data(interest_clock)
    assert np.array_equal(interest_clock[24:] + 2 * HOUR, clock)
    marker = (ANCHOR - int(p.time[0])) // HOUR
    pairs, info = coverage(p, STOP, marker - 44, TRIGGERS)
    np.testing.assert_allclose(
        pairs[-len(interest_clock) :], observations[:, :, 3] - observations[:, :, 4], rtol=1.0e-7, atol=1.0e-7
    )
    steps = directions(pairs, view, btc, model, clock)
    span = p.time[-len(clock) - 168 :]
    spot, received, overlap, revised = cash_ready(view, stored, span)
    decision = decide(view, steps, observations, spot, len(clock))
    audits = []
    for n in (6, 8, 24, 40, 48, 58, 67, len(clock)):
        stamp = int(clock[n - 1])
        fraction, other = source_view(state, read(BASIS / "trial.json"), stamp)
        values = directions(pairs[: len(fraction.panel.time)], fraction, other, model, clock[:n])
        np.testing.assert_allclose(values, steps[:n], atol=1.0e-9, rtol=0.0)
        local = decide(fraction, values, observations, spot, n)
        np.testing.assert_allclose(local.without_filter, decision.without_filter[:n], atol=1.0e-9, rtol=0.0)
        audits.append(
            [
                stamp,
                n,
                float(np.abs(values - steps[:n]).max()),
                float(np.abs(local.without_filter - decision.without_filter[:n]).max()),
            ]
        )
    local_checks = []
    for t in range(EARLY, STOP + 1, HOUR):
        i = (t - clock[0]) // HOUR
        packet = read(PRIMARY / "events" / str(t) / "inputs.json")
        previous = np.asarray(packet["previous"])
        np.testing.assert_allclose(previous, steps[i - 5 : i + 1], atol=1.0e-9, rtol=0.0)
        truncated, _ = source_view(state, read(BASIS / "trial.json"), t)
        ratios, _ = rawproof(truncated.panel, t)
        np.testing.assert_allclose(ratios, observations[24 + i - 5 : 25 + i, :, 2:5], atol=1.0e-7, rtol=0.0)
        ref = float(np.max(abs(previous - steps[i - 5 : i + 1])))
        check_proposal = -1.0
        if t >= SIGNAL + HOUR:
            _, record, _ = verify_signal(t)
            np.testing.assert_allclose(record["proposal"], decision.without_filter[i], atol=1.0e-9, rtol=0.0)
            np.testing.assert_array_equal(record["opposed"], decision.pressure_warning[i])
            np.testing.assert_array_equal(record["crowded"], decision.position_warning[i])
            check_proposal = float(np.max(abs(record["proposal"] - decision.without_filter[i])))
        local_checks.append([t, ref, check_proposal])
    print(
        "还原完成",
        len(clock),
        len(changes),
        len(info["prior_readings_retained"]),
        len(audits),
        local_checks,
        flush=True,
    )
    bars, liquidity = minute_series(stored, p)
    return (
        view,
        steps,
        observations,
        late,
        spot,
        received,
        decision,
        bars,
        liquidity,
        changes,
        audits,
        local_checks,
        overlap,
        revised,
    )


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
