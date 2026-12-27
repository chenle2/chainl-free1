import numpy as np
import pandas as pd
import pytest
from sim import rate_fit, rate_live, net_rate
from sim.basket import Panel
from sim.engine import ExecutionCosts
from microstructure.pool import rankings


def view():
    n = 1400
    names = tuple(f"X{i}" for i in range(20))
    rng = np.random.default_rng(603)
    price = np.exp(rng.normal(0, 0.003, size=(n + 1, 20)).cumsum(axis=0)) * 100
    op, close = price[:-1], price[1:]
    p = Panel(
        names,
        np.arange(n) * 3600,
        3600,
        op,
        np.maximum(op, close),
        np.minimum(op, close),
        close,
        np.full_like(op, 500000.0),
        np.full_like(op, 250000.0),
        np.zeros_like(op),
        np.full(20, 0.01),
    )
    contracts = {key: dict(minimum=0.001, step=0.001, notional=5) for key in names}
    return net_rate.from_frame(p, contracts)


def settings(p, stagger):
    rule = dict(factor="momentum_carry", lookback=336, direction=1, mode="both", k=2, stride=48)
    docs = dict(
        universe="20",
        leaders=[dict(rule=rule)],
        cutoff="2026-10-01",
        capital=10000.0,
        lag=1,
        turn_floor=0.005,
        costs=dict(spread=4.0, slippage=1.0, commission=5.0),
    )
    cohort = dict(asof="2026-12-01", source_end="2026-11-30", symbols=list(p.symbols))
    return rate_live.build(docs, cohort, 1, stagger)


@pytest.mark.parametrize("stagger", [False, True])
def test_frozen_signal_matches_full_replay_at_each_rebalance(stagger):
    market = view()
    p = market.panel
    m = settings(p, stagger)
    anchor = 1000
    target, interval = net_rate.targets(net_rate.factors(p), anchor, 1, m["spec"]["members"], stagger)
    for i in [anchor, anchor + interval, anchor + 4 * interval]:
        past = net_rate.RateMarket(
            p.cut(0, (i - 1) * 3600),
            market.volume[: i - 1],
            market.step,
            market.minimum,
            market.min_amount,
            market.live[: i - 1],
        )
        plan = rate_live.allocate(past, m, anchor * 3600, i * 3600)
        assert plan["due"]
        assert np.allclose(list(plan["weights"].values()), target[i - 2])
        assert abs(target[i - 2].sum()) < 1e-12
        assert np.max(abs(target[i - 2])) <= 0.25


def test_flat_prices_charge_both_sides_and_keep_idle_hours():
    market = view()
    f = market.panel
    f.open[:] = f.close[:] = 100.0
    w = np.zeros_like(f.open)
    w[1098:, 0:4] = 0.2
    pnl, drawdown, cost, carry, count, turn, peak, used = rate_fit.simulate(
        market, w, 1000, 1, 10000.0, 10000.0, ExecutionCosts(4, 1, 5), 1, 0.005
    )
    assert not pnl[:100].any() and len(pnl) == 400
    assert pnl.sum() == pytest.approx(-cost) and cost > 0 and carry == 0 and count == 4
    assert peak <= 0.98 and used > 0 and turn == pytest.approx(4 * 0.20 * 0.98 * 10000)
    w[1098:, 0:4] = 0.25
    full = rate_fit.simulate(market, w, 1000, 1, 10000.0, 10000.0, ExecutionCosts(4, 1, 5), 1, 0.005)
    assert full[4] > 4 and full[5] > 9800.0 and full[6] <= 0.98
    assert full[0].sum() == pytest.approx(-full[2])
    assert net_rate.rate_summary(pnl, 10000.0)["usdt_per_hour"] == pytest.approx(-cost / 400)


def test_ranking_uses_only_known_days_and_ignores_future_surges():
    dates = pd.date_range("2025-09-01", "2026-01-01", tz="UTC", inclusive="left").asi8 // 10**9
    symbols = ["A", "B", "C"]
    v = np.ones((len(dates), 3, 7))
    v[:, :, 4] = [1, 2, 3]
    r = rankings(v, symbols, dates, 2)
    v[90:, 0, 4] = 999
    later = rankings(v, symbols, dates, 2)
    assert r[0] == later[0]
    assert r[-1]["symbols"] != later[-1]["symbols"]


def test_cap_is_respected_when_equity_is_lower_and_liquidity_is_thin():
    state = {
        "capital": 10000.0,
        "positions": {"A": {"qty": 0}, "B": {"qty": 0}},
        "mark": {"nav": {"A": -3000.0, "B": 0.0}},
    }
    plan = dict(
        rate=True,
        due=True,
        weights={"A": 0.5, "B": -0.5},
        threshold=0.005,
        volume={"A": 1000.0, "B": 10000000.0},
    )
    rate_live.set_budget(state, {"allocation": plan}, {})
    assert plan["weights"]["A"] == 0.00025
    assert plan["weights"]["B"] == pytest.approx(-0.1715)


def test_resize_rejects_tiny_additions_and_accepts_reduce_only_orders():
    from sim import paper
    from sim.depth_cost import check_sizes

    model = settings(view().panel, False)
    state = paper.new_account(model, "trial", 3600)
    name = next(iter(state["positions"]))
    pos = state["positions"][name]
    rule = dict(step=0.001, minimum=0.001, notional=50.0)
    plan = dict(rate=True, volume={name: 10**8}, restore=True, threshold=0.005)
    book = dict(asks=[[44284.2, 5.0]], bids=[[44284.0, 5.0]])
    fills = []
    for i, units in enumerate([-53, -54, -52, 0]):
        plan["weights"] = {name: (units - 0.2 if units else 0) * 0.001 * 44284.1 / 10000.0}
        trade = paper.managed_fill(pos, name, plan, book, rule, 10000, model["scenario"]["costs"], i)
        if i == 1:
            assert trade is None and pos["qty"] == -0.053
            continue
        assert trade and trade["reduce_only"] == (i > 0)
        fills.append([i, name, trade["quantity"], 44284.1])
    assert pos["qty"] == 0
    assert check_sizes(fills, {name: rule}) == 1
    with pytest.raises(ValueError, match="增仓金额"):
        check_sizes(fills[:1] + [[1, name, -0.001, 44284.1]], {name: rule})


def test_reprice_matches_quantity_checks_and_keeps_unmatched_trades(tmp_path):
    from microstructure.watch import atomic_json
    from sim.depth_cost import reprice
    from sim.rate_audit import write_csv

    t1, t2 = "2026-10-01T00:00:00Z", "2026-10-01T01:00:00Z"
    atomic_json(
        tmp_path / "reconciled.json",
        dict(first_utc=t1, hours=2, fees=0.2, net=9.8, funding=0.0),
    )
    write_csv(
        tmp_path / "hours.csv",
        ["时间", "净收益", "净值"],
        [[t1, -0.2, 9999.8], [t2, 10, 10009.8]],
    )
    trades = [[t1, "A", -1, 100, 0.1, 1e7, 0.01], [t2, "A", 1, 90, 0.1, 1e7, 0.01]]
    write_csv(
        tmp_path / "fills.csv",
        ["时间", "代号", "数量", "基准", "费用", "容量", "精度"],
        trades,
    )
    rules = {"A": dict(step=0.01, minimum=0.01, notional=5.0)}
    stamp = int(pd.Timestamp(t1).timestamp())
    slot = dict(px=99.9, quantity=10.0, band=0.2, stamp=stamp + 60)
    index = {(t1, "A", False, 100): {"60": slot}}
    m, rows = reprice(tmp_path, index, rules, 60, 5.0, 0.0, 20.0)
    assert m["matched"] == 1 and m["missing"] == pytest.approx(90.0) and len(rows) == 2
    assert m["net"] == pytest.approx(10.0 - (0.1 + 99.9 * 0.0005) - (0.1 + 90.0 * 0.002))
    slot["stamp"] -= 1
    with pytest.raises(ValueError, match="盘口时间"):
        reprice(tmp_path, index, rules, 60, 5.0, 0.0, 20.0)


def test_regime_signals_equal_frozen_partial_history_and_control():
    from sim.rotation import collect
    from sim.rotation_eval import allocations, baselines, targets

    market = view()
    panel = market.panel
    short = dict(factor="skew", lookback=672, direction=1, mode="short", k=4, stride=6)
    rules = baselines()
    rules["variable"] = [
        dict(stride=12, k=4, buying="quality", selling="skew", regime="trend_672", bias="sign"),
        dict(stride=48, k=2, buying="carry", selling="trend_skew", regime="neutral", bias="balanced"),
    ]
    initial = allocations(collect(panel), rules)
    reference = net_rate.signals(net_rate.factors(panel), short)
    np.testing.assert_allclose(initial["short"][0][1], reference)
    for n in (1001, 1097):
        truncated = panel.cut(0, n * 3600)
        online = allocations(collect(truncated), rules)
        for name in initial:
            expected, step = targets(initial[name], 1000, 1, panel.close.shape)
            actual, cadence = targets(online[name], 1000, 1, truncated.close.shape)
            np.testing.assert_allclose(expected[n - 1], actual[-1], atol=1e-10)
            assert step == cadence and np.max(abs(expected)) <= 0.25
            assert np.sum(abs(expected), axis=1).max() <= 1 + 1e-10


def test_restored_pool_uses_only_known_dates_and_displaces_lowest_volume():
    from sim.archived_pool import augment
    from sim.basket import timestamp, utc

    edge = timestamp("2024-02-01")
    original = dict(
        meta={"A": {}, "B": {}},
        cohorts=[dict(asof=utc(edge), source_end=utc(edge - 86400), symbols=["A", "B"], volume=[30, 10])],
    )
    daily = dict(old=dict(symbol="C", dates=[(edge - i * 86400, 20) for i in range(2, 92)]))
    restored, extra = augment(original, daily, {"C": {}}, 2, edge, edge + 86400)
    assert restored["cohorts"][0]["symbols"] == ["A", "C"]
    assert restored["restored"][0]["removed"] == ["B"]
    assert extra["cohorts"][0]["symbols"] == ["C"]
    daily["old"]["dates"].append((edge - 86400, 1000000))
    assert augment(original, daily, {"C": {}}, 2, edge, edge + 86400) == (restored, extra)
    daily["old"]["dates"].pop(0)
    assert not augment(original, daily, {"C": {}}, 2, edge, edge + 86400)[0]["restored"]


def test_aggregate_trades_follow_direction_and_participation_limit(tmp_path):
    from zipfile import ZipFile
    from microstructure.rate_tape import extract
    from sim.basket import timestamp

    t = "2026-10-01T06:00:00Z"
    stamp = timestamp(t) * 1000
    file = tmp_path / "trades.zip"
    rows = ["transact_time,quantity,price,is_buyer_maker"]
    for lag in (0, 60000, 180000):
        rows.extend(
            [
                f"{stamp + lag},10,99,true",
                f"{stamp + lag + 500},20,101,false",
                f"{stamp + lag + 950},20,102,false",
            ]
        )
    with ZipFile(file, "w") as z:
        z.writestr("trades.csv", "\n".join(rows))
    buy, sell = extract(file, [["a", t, "M", 1.5, 100], ["a", t, "N", -1, 100]], 0.05)
    assert list(buy["slots"]) == ["0", "60", "180"]
    assert buy["slots"]["0"]["px"] == pytest.approx((101.0 + 0.5 * 102.0) / 1.5)
    assert not sell["slots"]


def test_walk_forward_excludes_latest_month_and_fails_on_missing_history(tmp_path):
    from microstructure.watch import atomic_json
    from sim.basket import timestamp
    from sim.rotation_eval import baselines
    from sim.rotation_fit import save_month
    from sim.rotation_select import decisions, shift

    rules = [baselines()["short"][0], baselines()["neutral_fixed"][0]]
    first = timestamp("2025-01-01")
    atomic_json(tmp_path / "rotation.json", rules)
    for month in range(4):
        data = np.zeros((2, 8))
        data[:, 0] = [4, 2] if month != 3 else [-1000, 1000]
        cfg = dict(start=shift(first, month), end=shift(first, month + 1), capital=10000.0)
        save_month(tmp_path / f"2025-{month + 1:02d}.npz", cfg, rules, data)
    plan = decisions(tmp_path, shift(first, 4), shift(first, 6), first, 3, 1, 3.0)
    early, later = plan["selection"].values()
    assert early["groups"]["raw"] == [rules[0]] and later["groups"]["raw"] == [rules[1]]
    with pytest.raises(ValueError):
        decisions(tmp_path, shift(first, 4), shift(first, 6), first, 3, 0, 3.0)


def test_rolling_ridge_keeps_lag_and_uses_only_closed_funding_periods():
    from dataclasses import replace
    from sim.rate_learning import columns, training, fit_ridge
    from sim.ridge_signal import predict

    v = view()
    v = replace(v, panel=replace(v.panel, symbols=("BTCUSDT",) + v.panel.symbols[1:]))
    panel = v.panel
    labels, x = columns(panel)
    initial = training(v, x, 720, 1, 6, 48, 24)
    panel.funding[720, 0] = 1
    prior = training(v, x, 720, 1, 6, 48, 24)
    np.testing.assert_array_equal(initial.y[0], prior.y[0])
    panel.funding[721, 0] = 1
    later = training(v, x, 720, 1, 6, 48, 24)
    assert later.y[0, 1] < initial.y[0, 1]
    assert later.end <= panel.time[-24]
    with pytest.raises(ValueError, match="标签结束"):
        fit_ridge([later], later.end - 1, 0.1)
    mean, scale, ridge, _, _ = fit_ridge([later], later.end, 0.1)
    state = dict(terms=labels, mean=mean, scale=scale, beta=ridge.coef_[0], intercept=ridge.intercept_[0])
    full = predict(panel, state)
    prefix = predict(panel.cut(0, 1150 * 3600), state)
    np.testing.assert_allclose(prefix, full[:1150], atol=1e-10)


def test_controlled_short_respects_funding_filter_and_does_not_reopen_early():
    from dataclasses import replace
    from sim.ridge_signal import prepare, protected
    from sim.carry_control import grid

    v = view()
    p = replace(v.panel, symbols=("BTCUSDT",) + v.panel.symbols[1:])
    p.close[:] = 100
    p.close[998:, 0] = 112
    p.funding[998, 0] = -0.25
    prediction = np.broadcast_to(np.arange(20, dtype=float), p.close.shape)
    inputs = prepare(p, {"risk_ridge_48": prediction})
    cfg = dict(base="ridge", regime="all", filter="squeeze", switch=72, stride=6)
    target = protected(inputs, 1000, 1, cfg)
    assert target[997, 0] == -0.25
    assert target[998, 0] == 0 and target[1001, 0] == 0
    assert target[1022, 0] == -0.25
    matched = next(weights for name, weights in grid(inputs, 1000, 1) if name == cfg)
    np.testing.assert_array_equal(target, matched)
    assert np.all(abs(target).sum(axis=1) <= 1)


def test_position_archives_are_time_aligned_and_missing_hours_keep_the_reference(tmp_path):
    from contextlib import closing
    from dataclasses import replace
    from datetime import datetime, timezone
    from io import BytesIO
    import sqlite3
    from zipfile import ZipFile
    import zlib

    from microstructure.positioning import decode, FIELDS
    from sim.position_signals import combined, load, select

    market = view()
    sliced = market.panel.cut(0, 24 * 3600)
    data = ["create_time,symbol," + ",".join(FIELDS)]
    for i in reversed(range(288)):
        if 12 <= i < 18:
            continue
        stamp = datetime.fromtimestamp(i * 300, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        data.append(f"{stamp},S,{i + 1},300,4,2.5,1.9,0.8")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr("positions.csv", "\n".join(data))
    raw, count = decode(buffer.getvalue(), "S", 0)
    assert count == 282 and raw[0, 0] == 1 and raw[-1, 0] == 288
    with pytest.raises(ValueError, match="日期"):
        decode(buffer.getvalue(), "S", 86400)
    database = tmp_path / "positioning.sqlite3"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE readings(symbol,day,digest,samples)")
        for j, symbol in enumerate(sliced.symbols):
            series = raw.copy()
            series[:, 3] *= len(sliced.symbols) - j
            db.execute(
                "INSERT INTO readings VALUES(?,?,?,?)", (symbol, 0, "ok", zlib.compress(series.tobytes()))
            )
    observations = load(database, sliced)
    assert observations.coverage[1, 0, 0] == 6 and np.isnan(observations.entries[1, 0, 0])
    core, signals = combined(sliced, observations)
    spec = dict(base="momentum", feature="position", scale=0.5, mode="both", k=2)
    target = select(core, signals, spec)
    baseline = select(core, signals, dict(spec, scale=0.0))
    np.testing.assert_array_equal(target[1], baseline[1])
    assert target[2, 0] == 0.25 and baseline[2, 0] == -0.25
    altered = observations.entries.copy()
    altered[6:, :, 3] *= -2
    state = replace(observations, entries=altered)
    before, updated = combined(sliced, state)
    changed = select(before, updated, spec)
    np.testing.assert_array_equal(target[:6], changed[:6])
    assert np.any(changed[6:] != target[6:])


def test_delayed_exit_waits_for_completed_prices_and_cooldown():
    from dataclasses import replace

    v = view()
    src = v.panel
    price = np.full_like(src.open, 100.0)
    close = price.copy()
    close[1000, 0] = 110.0
    price[1001, 0] = 110.0
    override = replace(
        src, open=price, close=close, high=np.maximum(price, close), low=np.minimum(price, close)
    )
    v = replace(v, panel=override)
    target = np.zeros_like(price)
    target[:, 0] = -0.25
    costs = ExecutionCosts(4.0, 1.0, 5.0)
    args = (v, target, 1000, 1, 10000.0, 10000.0, costs, 1, 0.005)
    baseline = rate_fit.simulate(*args)
    same = rate_fit.exits(*args, 0.0025, 0.25, (0.0, False, 24, 1, 10.0))
    np.testing.assert_allclose(baseline[0], same[0])
    later = rate_fit.exits(*args, 0.0025, 0.25, (0.05, False, 24, 1, 10.0))
    assert later[-1] == 1
    np.testing.assert_allclose(baseline[0][:2], later[0][:2])
    assert later[0][2] < 0 and not later[0][3:26].any() and later[0][26] < 0
    direct = rate_fit.exits(*args, 0.0025, 0.25, (0.05, False, 24, 0, 10.0))
    assert direct[-1] == 1 and later[0][1] > direct[0][1]


@pytest.mark.parametrize(
    "gains,reinvest,base", [(22000, True, 32000), (22000, False, 10000), (-5000, True, 5000)]
)
def test_reinvestment_compounds_only_available_equity(gains, reinvest, base):
    from sim import paper

    config = settings(view().panel, False)
    book = dict(asks=[[100.01, 1000.0]], bids=[[99.99, 1000.0]])
    state = paper.new_account(config, "prior", 0)
    names = list(state["positions"])[:4]
    state["mark"] = dict(nav={s: gains / 4 for s in names})
    plan = dict(
        rate=True,
        due=True,
        weights={s: -0.25 for s in names},
        threshold=0.005,
        volume={s: 1.0e9 for s in names},
        reinvest=reinvest,
    )
    rate_live.set_budget(state, {"allocation": plan}, {})
    rule = dict(step=0.001, minimum=0.001, notional=5.0)
    for s in names:
        fill = paper.managed_fill(
            state["positions"][s], s, plan, book, rule, 10000.0, config["scenario"]["costs"], 1000
        )
        assert fill and fill["quantity"] < 0
    amount = sum(abs(q["qty"]) * 100 for q in state["positions"].values())
    assert 0.98 * base - 0.41 <= amount <= 0.98 * base + 1e-8 and amount <= 10000 + gains
    if reinvest:
        plan["position_base"] += 500.0
        with pytest.raises(ValueError, match="资金"):
            paper.managed_fill(
                state["positions"][s], s, plan, book, rule, 10000.0, config["scenario"]["costs"], 1100
            )


def test_execution_receipt_replays_volume_weighted_fill_and_detects_inconsistency(tmp_path):
    import hashlib
    import json

    from microstructure.watch import atomic_json
    from sim import paper, book_receipt
    from sim.reconcile import recompute

    folder = tmp_path / "verified"
    folder.mkdir()
    model = settings(view().panel, False)
    file = folder / "model.json"
    atomic_json(file, model)
    account = paper.new_account(model, hashlib.sha256(file.read_bytes()).hexdigest(), 7200)
    symbol = next(iter(account["positions"]))
    level = {"bids": [[99.99, 5.0], [99.96, 50.0]], "asks": [[100.01, 5.0], [100.05, 60.0]], "E": 7200001}
    stamp = 7200100
    rule = dict(step=0.001, minimum=0.001, notional=5.0)
    allocation = dict(
        rate=True,
        weights={s: 0.25 if s == symbol else 0 for s in account["positions"]},
        threshold=0.005,
        volume={s: 1e7 for s in account["positions"]},
        due=True,
    )
    signal = dict(allocation=allocation, boundary=7200, issued=7000, input_end=3600)
    account["mark"] = dict(nav={s: 0.0 for s in account["positions"]})
    rate_live.set_budget(account, signal, {})
    fill = paper.managed_fill(
        account["positions"][symbol],
        symbol,
        allocation,
        level,
        rule,
        10000.0,
        account["scenario"]["costs"],
        stamp,
    )
    fill["book_sha256"] = book_receipt.save(folder, 7200, symbol, stamp, level, rule)
    account["trades"].append(fill)
    account["forecasts"].append(signal)
    account["books_since"] = 7200
    account["next"] = 10800
    saved = folder / "paper.json"
    atomic_json(saved, account)
    assert recompute(tmp_path, "verified")["checked_books"] == 1
    original = fill["price"]
    fill["price"] += 0.03
    atomic_json(saved, account)
    with pytest.raises(ValueError, match="模拟成交价"):
        recompute(tmp_path, "verified")
    fill["price"] = original
    atomic_json(saved, account)
    receipt = book_receipt.location(folder, 7200, symbol)
    changed = json.loads(receipt.read_text())
    changed["book"]["asks"][0][1] = 1.0
    atomic_json(receipt, changed)
    with pytest.raises(ValueError, match="盘口摘要"):
        recompute(tmp_path, "verified")


def test_matched_sizing_replays_same_quote_and_charges_prior_inventory(tmp_path):
    from contextlib import closing

    from microstructure.funding import connect
    from microstructure.watch import atomic_json, open_db
    from sim import book_receipt
    from sim.size_replay import replay

    model = settings(view().panel, False)
    s = model["spec"]["symbols"][0]
    folder = tmp_path / "paired"
    folder.mkdir()
    (tmp_path / "depth").mkdir()
    for stamp, price in [(10800, 110.0), (14400, 120.0)]:
        received = stamp * 1000 - 10000
        book = dict(bids=[[price - 0.01, 100]], asks=[[price + 0.01, 100]], E=received, received=received)
        atomic_json(tmp_path / "depth" / f"{stamp}.json", {s: book})
        with closing(open_db(tmp_path / "quotes.sqlite3")) as db, db:
            db.execute(
                "insert into quotes values (?,?,?,?,?,?,?,?,?,?)",
                (received, s, price, price - 0.01, price + 0.01, 100, 100, 1, 1, received),
            )
    with closing(connect(tmp_path)) as funding, funding:
        funding.execute("insert into payments values (?,?,?,?)", (s, 10800000, 0.001, 110.0))
    stamp = 10800007
    book_receipt.save(
        folder,
        10800,
        s,
        stamp,
        dict(bids=[[109.99, 100.0]], asks=[[110.01, 100.0]], E=stamp - 1),
        dict(step=0.001, minimum=0.001, notional=5.0),
    )
    plan = dict(
        requested={k: 0.25 if k == s else 0.0 for k in model["spec"]["symbols"]},
        scheduled=True,
        rate=True,
        volume={k: 1e8 for k in model["spec"]["symbols"]},
        threshold=0.005,
    )
    account = dict(
        first=7200,
        next=18000,
        model="history",
        capital=10000.0,
        books_since=10800,
        forecasts=[
            dict(boundary=7200, due=[], allocation=dict(due=True)),
            dict(boundary=10800, due=[s], allocation=plan),
        ],
        trades=[dict(symbol=s, ts=7200010, quantity=10.0, price=100.0, fee=0.5)],
        hours=[dict(end=t, invalid=False) for t in (10800, 14400)],
    )
    fixed = replay(tmp_path, "paired", account, model, False)
    compound = replay(tmp_path, "paired", account, model, True)
    assert fixed["hourly"][0] == compound["hourly"][0]
    assert fixed["funding"] == compound["funding"] == pytest.approx(1.1)
    assert compound["net"] > fixed["net"] and compound["fees"] > fixed["fees"]


def test_depth_reuse_checks_direction_capacity_and_bands():
    from microstructure.rate_depth import reuse

    hour = "2026-11-05T05:00:00Z"
    slots = {str(lag): dict(quantity=11.0, band=0.2, px=99.8, stamp=lag) for lag in (0, 60, 180)}
    source = dict(
        orders=[dict(account="a", time=hour, symbol="A", delta=-2.0, reference=100.0, slots=slots)],
        url="file.zip",
        sha256="verified",
    )
    archive = {"A": source}
    request = ["b", hour, "A", -10.0, 100.0]
    result = reuse(archive, [request])
    assert result["orders"][0]["account"] == "b" and result["orders"][0]["delta"] == -10.0
    assert result["orders"][0]["slots"] == slots
    assert reuse(archive, [["b", hour, "A", 10.0, 100.0]]) is None
    assert reuse(archive, [["b", hour, "A", -12.0, 100.0]]) is None
    slots["60"]["band"] = 1.0
    assert reuse(archive, [["b", hour, "A", -1.0, 100.0]]) is None
    assert reuse(archive, [request]) is not None


def test_block_statistics_preserve_idle_hours_and_fixed_timeline():
    from sim.execution_report import bootstrap, sensitivity

    days = np.repeat([0.0, 3.0, -1.0, 1.0], 24)
    indexes = bootstrap(4, 2, 100, 11)
    for i in range(0, 4, 2):
        np.testing.assert_array_equal(indexes[:, i + 1], (indexes[:, i] + 1) % 4)
    report = sensitivity(days, 0, indexes)
    assert report["best_net"] == 72.0 and report["ex_day"] == 0
    assert report["ex_three"] == -0.25 and report["best_day"] == "1970-01-02"


def test_position_feed_timestamps_match_five_minute_archive_boundaries():
    from microstructure.position_rest import align

    stamp = 1800000
    rows = {
        "openInterestHist": [dict(timestamp=stamp, sumOpenInterest="10", sumOpenInterestValue="250")],
        "topLongShortAccountRatio": [dict(timestamp=stamp, longShortRatio="1.5")],
        "topLongShortPositionRatio": [dict(timestamp=stamp, longShortRatio="1.3")],
        "globalLongShortAccountRatio": [dict(timestamp=stamp, longShortRatio="2.1")],
        "takerlongshortRatio": [dict(timestamp=stamp - 300000, buySellRatio="1.3333", buyVol="4", sellVol="3")],
    }
    data = align(rows, 1800, 2400)
    np.testing.assert_allclose(data[0], [10, 250, 1.5, 1.3, 2.1, 4 / 3], rtol=1e-6)
    assert np.isnan(data[1]).all()
    rows["openInterestHist"].append(rows["openInterestHist"][0])
    with pytest.raises(ValueError, match="时间戳重复"):
        align(rows, 1800, 2400)


def test_replay_uses_new_size_when_executions_change_future_capital():
    from sim.execution_prices import Pricing, SampledPrices
    from sim.basket import utc

    data = SampledPrices()
    base = dict(symbol="ABC", time=utc(3600), delta=-2.0, reference=100.0)
    small = dict(stamp=3601, band=0.2, quantity=2.5, px=99.9)
    large = dict(stamp=3601, band=1.0, quantity=9.0, px=99.6)
    tape = dict(source="aggTrades", curve=[[1.5, 100.1, 3660000], [1.0, 100.4, 3661000]])
    data.add(
        dict(
            sha256="0" * 64,
            orders=[
                dict(base, slots={"0": small}),
                dict(base, slots={"0": large}),
                dict(base, delta=1.0, slots={"60": tape}),
            ],
        )
    )
    assert data.get(3600, "ABC", -1, 0)[0] == 99.9
    assert data.get(3600, "ABC", -3, 0)[0] == 99.6
    assert data.get(3600, "ABC", 2, 60)[0] == pytest.approx((100.1 * 1.5 + 100.4 * 0.5) / 2)
    assert data.get(3600, "ABC", 3, 60) is None
    price = Pricing(data, dict(slippage=0.0, commission=0.0), 0, 20)
    assert price(3600, "ABC", -3, 100, 1e6, 0.25, True) == pytest.approx(1.2)
    assert price(3600, "ABC", -10, 100, 1e6, 0.25, True) == pytest.approx(2.25)
    assert price.totals["estimated"] == 1000.0 and len(price.missing) == 1


def test_rebound_requires_majority_decline_and_completed_bar_delay():
    from dataclasses import replace
    from sim.market_recovery import apply

    frame = view().panel
    values = np.full_like(frame.close, 100.0)
    raw = np.full_like(values, -0.05)
    values[998:, :9] = 80.0
    values[1004:, 9:11] = 80.0
    rules = dict(period=24, log_loss=0.08, duration=72, check=6, long_fraction=1.0)
    target, mode = apply(replace(frame, close=values), raw, rules, 1000, 1)
    assert not mode[998] and mode[1004]
    assert np.all(target[998] == -0.05) and np.all(target[1004] == 0.05)
    assert mode[1088] and not mode[1100]
    values[1090:] = 130.0
    updated, _ = apply(replace(frame, close=values), raw, rules, 1000, 1)
    np.testing.assert_array_equal(updated[:1090], target[:1090])


def test_changed_price_tick_is_effective_only_on_later_orders():
    from dataclasses import replace
    from sim.liquid_panel import price_increments

    market = view()
    p = market.panel
    first = 1000
    rules = {name: dict(tick=1.0) for name in p.symbols}
    old = price_increments(rules, p.symbols, p.time)
    rules[p.symbols[0]]["tick_history"] = [dict(at=int(p.time[first + 5]) + 120, tick=0.001)]
    ticks = price_increments(rules, p.symbols, p.time)
    assert ticks[first + 5, 0] == 1 and ticks[first + 6, 0] == 0.001
    frame = replace(p, ticks=ticks, open=np.full_like(p.open, 100.0), close=np.full_like(p.close, 100.0))
    subset = frame.cut(int(p.time[first]), int(p.time[first + 8]))
    np.testing.assert_array_equal(subset.ticks, ticks[first : first + 8])
    current = replace(market, panel=frame)
    earlier = replace(market, panel=replace(frame, ticks=old))
    w = np.zeros_like(p.close)
    w[first + 4 :, 0] = 0.2
    args = (w, first, 1, 1e4, 1e4, ExecutionCosts(4.0, 1.0, 5.0), 1, 0.005)
    new = rate_fit.simulate(current, *args)
    baseline = rate_fit.simulate(earlier, *args)
    assert new[2] < baseline[2] and new[0].sum() > baseline[0].sum()
    assert np.all(new[0][:6] == 0)


def test_fallback_requires_enough_trade_size_and_records_execution_delay():
    from sim.execution_prices import SampledPrices

    samples = SampledPrices()
    tape = dict(source="aggTrades", seconds=30, curve=[[1.0, 20.0, 1500.0]])
    longer = dict(source="aggTrades", seconds=300, curve=[[1.0, 20.0, 1500.0], [1.0, 21.0, 71000.0]])
    row = dict(time="1970-01-01T00:00:00Z", symbol="A", delta=1.0)
    samples.add(dict(sha256="f" * 64, orders=[dict(row, slots={"0": tape}), dict(row, slots={"0": longer})]))
    assert samples.get(0, "A", 1.0, 0) == (20.0, 1, "tape")
    assert samples.get(0, "A", 2.0, 0) == (20.5, 71, "extended")
    assert samples.get(0, "A", 3.0, 0) is None


def test_mark_price_check_detects_unsustainable_short_between_hourly_closes():
    from sim.mark_risk import mark_path, upper_at_adverse_price

    inventory = np.array([[12500.0, 10000.0, -25.0, 0.0]])
    grid = np.array([3600])
    marks = np.full((60, 2, 3), 100.0)
    marks[12, 0] = [540.0, 70.0, 530.0]
    times, nav, worst, distance = mark_path(inventory, grid, 3600, marks, 0.01)
    ceiling = upper_at_adverse_price(inventory, grid, 3600, marks)
    assert times[12] == 4320 and nav[-1] == 10000 and nav[12] < 0 and ceiling[12] < 0
    assert np.all(ceiling >= worst) and distance[12] < nav[12]
    inventory[0, :3] = [10500.0, 10000.0, -5.0]
    assert np.min(upper_at_adverse_price(inventory, grid, 3600, marks)) > 0


def test_short_limit_reacts_to_prior_peak_only_after_scheduled_observation():
    from dataclasses import replace
    from sim.portfolio_policy import overlay

    p = view().panel
    early = np.full_like(p.open, 100.0)
    peak = early.copy()
    peak[1003, 0] = 250.0
    peak[1004, 1] = 300.0
    p = replace(p, close=early, high=peak)
    raw = np.zeros_like(early)
    raw[:, :4] = [-0.25, 0.25, 0.25, -0.25]
    params = dict(short_guard=dict(period=72, drop=0.5, maximum=0.05, check=6))
    w, cadence, _, _, restricted = overlay(p, raw, 48, 1000, 1, params, None)
    assert cadence == 6 and w[1003, 0] == -0.25
    assert w[1004, 0] == -0.05 and w[1004, 1] == 0.25
    assert restricted[1004, 0] and not restricted[1004, 1]
    assert w[1070, 0] == -0.05 and w[1076, 0] == -0.25
    assert np.max(abs(w).sum(axis=1)) <= 1


def test_btc_state_changes_only_at_observed_regime_boundaries():
    from dataclasses import replace
    from sim.portfolio_policy import overlay

    p = view().panel
    p = replace(p, symbols=("BTCUSDT", *p.symbols[1:]))
    model = dict(
        market_cycle=dict(days=200, symbol="BTCUSDT", loss=0.15, lookback=672, count=4, check=72, stride=6)
    )
    ref = p.close[:, 0].copy()
    ref[1000:] = p.close[1000:, 0] * 2.0
    raw = np.zeros_like(p.close)
    weights0, _, _, weak, _ = overlay(p, raw, 6, 1000, 1, model, ref)
    assert not weak[1069] and weak[1070]
    assert not weights0[1069].any() and np.sum(weights0[1070]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="市场基准"):
        overlay(p, raw, 6, 1000, 1, model, None)


def test_announcement_after_rebalance_cannot_change_that_orders_size():
    from dataclasses import replace

    v = view()
    p = v.panel
    flat = np.full_like(p.open, 100.0)
    ticks = np.full(20, 0.001)
    clean = replace(v, panel=replace(p, open=flat, close=flat, ticks=ticks))
    debit = np.zeros_like(flat)
    debit[1001, :4] = 5.0
    charged = replace(clean, panel=replace(clean.panel, funding=debit))
    w = np.zeros_like(flat)
    w[:, :4] = 0.25
    args = (w, 1000, 1, 1.0e4, 1.0e4, ExecutionCosts(4.0, 1.0, 5.0), 1, 0.005, 0.0025, 0.25)
    _, before = rate_fit.inventory(clean, *args)
    result, after = rate_fit.inventory(charged, *args)
    np.testing.assert_allclose(before[:2, 2:], after[:2, 2:])
    assert before[1, 1] == after[1, 1]
    assert result[3] == pytest.approx(490.0) and before[1, 0] - after[1, 0] == pytest.approx(490.0)
    assert after[2, 2] < before[2, 2]
    assert after[2, 1] == pytest.approx(before[2, 1] - 490.0)


def test_unchanged_target_keeps_units_when_order_book_moves():
    from sim import paper

    state = paper.new_account(settings(view().panel, False), "fixed", 0)
    symbol = next(iter(state["positions"]))
    state["positions"][symbol].update(qty=19.59, entry=100.0, cash=-1959.0)
    state["mark"] = dict(nav={symbol: 0.0})
    plan = dict(rate=True, due=True, threshold=0.005, volume={symbol: 1.0e8}, weights={symbol: 0.2})
    rate_live.set_budget(state, dict(allocation=plan), {symbol: [100.0]})
    assert plan["preserve_units"] == [symbol]
    later = dict(asks=[[100.26, 50.0]], bids=[[100.24, 50.0]])
    order = paper.managed_fill(
        state["positions"][symbol],
        symbol,
        plan,
        later,
        dict(step=0.001, minimum=0.001, notional=5.0),
        10000.0,
        state["scenario"]["costs"],
        0,
    )
    assert order is None and state["positions"][symbol]["qty"] == 19.59


def test_repricing_over_budget_still_trims_quantities_after_deadband():
    plan = dict(rate=True, due=True, threshold=0.005, volume={}, weights={})
    state = dict(positions={}, capital=10000.0, mark={"nav": {}})
    quotes = {}
    for s in "ABCD":
        state["positions"][s] = {"qty": 24.55}
        state["mark"]["nav"][s] = 0.0
        plan["weights"][s] = 0.25
        plan["volume"][s] = 1.0e7
        quotes[s] = [100.0]
    rate_live.set_budget(state, {"allocation": plan}, quotes)
    assert not plan["preserve_units"]
    assert sum(plan["weights"].values()) == pytest.approx(0.98)


def test_large_open_gap_revalidates_a_previously_unchanged_position():
    from dataclasses import replace
    from sim import paper

    v = view()
    p = v.panel
    first = 1000
    price = np.full_like(p.open, 100.0)
    price[first + 1 :] = 103.0
    close = price.copy()
    market = replace(v, panel=replace(p, open=price, close=close))
    target = np.zeros_like(price)
    target[:, :4] = -0.25
    costs = ExecutionCosts(4.0, 1.0, 5.0)
    result, ledger = rate_fit.inventory(
        market, target, first, 1, 10000.0, 10000.0, costs, 1, 0.005, 0.0025, 0.25
    )
    assert result[6] <= 0.981 and abs(ledger[1, 2]) < abs(ledger[0, 2])
    model = settings(p, False)
    account = paper.new_account(model, "sample", 0)
    symbol = p.symbols[0]
    pos = account["positions"][symbol]
    pos.update(qty=-24.5, entry=100.0, cash=2450.0)
    account["mark"] = dict(nav={symbol: 0.0})
    plan = dict(rate=True, due=True, weights={symbol: -0.25}, threshold=0.005, volume={symbol: 1e8})
    rate_live.set_budget(account, dict(allocation=plan), {symbol: [100.0]})
    assert symbol in plan["preserve_units"]
    order = paper.managed_fill(
        pos,
        symbol,
        plan,
        dict(bids=[[102.99, 30]], asks=[[103.01, 30]]),
        dict(step=0.001, minimum=0.001, notional=5),
        10000.0,
        model["scenario"]["costs"],
        1000,
    )
    assert order["reduce_only"] and order["quantity"] > 0 and abs(pos["qty"]) * 103 <= 2450.0


def test_position_observations_match_the_first_and_last_hour_of_decision():
    from dataclasses import replace

    from sim.basket import utc
    from sim.position_signals import PositionData
    from sim.position_study import observation_window

    p = view().panel
    data = np.ones((*p.close.shape, 6))
    first = 960
    data[first - 170, 0, 0] = np.nan
    data[-2:] = np.nan
    obs = PositionData(p.time, p.symbols, data, np.isfinite(data) * 12)
    meta = observation_window(obs, first, 1)
    assert meta["first"] == utc(p.time[first - 170])
    assert meta["last"] == utc(p.time[-3])
    assert meta["active_hours"] == meta["hours"] == len(p.time) - first
    assert meta["current"] == 1.0 and meta["fraction"] < 1.0
    updated = data.copy()
    updated[-2:] = 10.0
    assert observation_window(replace(obs, entries=updated), first, 1) == meta
    updated[first - 170] = 3.0
    assert observation_window(replace(obs, entries=updated), first, 1)["source"] != meta["source"]
    with pytest.raises(ValueError, match="历史长度"):
        observation_window(obs, 169, 1)



def test_staged_rolling_portfolio_reuses_only_predictions_since_launch():
    from dataclasses import replace

    from sim.rate_learning import columns, training, fit_ridge
    from sim.ridge_signal import prepare, predict, protected, staggered

    v = view()
    v = replace(v, panel=replace(v.panel, symbols=("BTCUSDT",) + v.panel.symbols[1:]))
    p = v.panel
    known = p.cut(0, 960 * 3600)
    seed = replace(v, panel=known, volume=v.volume[:960], live=v.live[:960])
    fields, x = columns(known)
    training_data = training(seed, x, 720, 1, 6, 48, 24)
    mean, scale, ridge, _, _ = fit_ridge([training_data], 960 * 3600, 0.1)
    regressor = dict(terms=fields, mean=mean, scale=scale, beta=ridge.coef_[0], intercept=ridge.intercept_[0])
    rule = dict(base="ridge", regime="mix", filter="squeeze", switch=72, stride=6, entry_hours=6)
    template = settings(p, False)
    template.update(spec=dict(template["spec"], members=[rule]), regressor=regressor)
    data = prepare(p, {"risk_ridge_48": predict(p, regressor)})
    phase = 1000
    live = protected(data, phase, 1, rule)
    n = np.arange(len(p.time), dtype=float)[:, None]
    rolling = staggered(n, phase, 1, 72, 6)
    assert rolling[998, 0] == 998
    assert rolling[1004, 0] == 998 + 6 / 12
    assert rolling[1070, 0] == 1070 - 33
    assert np.all(rolling[:, 0] <= n[:, 0])
    with pytest.raises(ValueError, match="分批"):
        staggered(n, phase, 1, 72, 5)
    for when in (1000, 1006, 1048, 1072, 1204):
        frame = p.cut(0, (when - 1) * 3600)
        past = replace(v, panel=frame, volume=v.volume[: when - 1], live=v.live[: when - 1])
        plan = rate_live.allocate(past, template, phase * 3600, when * 3600)
        assert plan["due"] and plan["stride"] == 6
        np.testing.assert_allclose(list(plan["weights"].values()), live[when - 2], atol=1e-12)



def test_rolling_capital_uses_full_calendar_months_and_preserves_leap_days(tmp_path):
    import csv

    from sim.basket import timestamp
    from sim.start_dates import export, starts, summarize
    from sim.validated_reports import window_data
    from microstructure.watch import atomic_json

    first = timestamp("2024-01-01")
    end = timestamp("2024-04-01")
    dates = list(starts(first, end, [1, 3]))
    assert len(dates) == 4 and dates[1] == (3, first, end)
    assert (dates[2][2] - dates[2][1]) // 3600 == 29 * 24
    with pytest.raises(ValueError, match="第一天"):
        list(starts(first, end - 3600, [1]))

    periods = []
    for n, a, b in dates:
        schedule = np.zeros((b - a) // 3600)
        schedule[-1] = 10.0 if a == first else -1.0
        metrics = net_rate.rate_summary(schedule, 10000.0)
        metrics.update(fees=0.0, funding=0.0, average_nominal=0.0, stopped=None)
        periods.append((n, a, b, {"account": {k: metrics for k in ("0", "stress", "later")}}))
    rows, summary = summarize(periods)
    export(tmp_path, rows, summary)
    with (tmp_path / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 2 and table[0]["盈利起点数"] == "1"
    assert float(table[0]["按时长加权每小时净收益 USDT"]) == pytest.approx(8.0 / (91 * 24))
    assert float(table[0]["每小时净收益中位数"]) < 0
    assert float(table[1]["每小时净收益中位数"]) == pytest.approx(10.0 / (91 * 24))
    atomic_json(tmp_path / "versions.json", {"account": "012345"})
    grouped = window_data([tmp_path], "account", "012345")
    assert grouped["start"] == "2024-01-01" and grouped["end"] == "2024-04-01"
    assert grouped["periods"][0]["count"] == 3 and grouped["periods"][1]["positive"] == 1
    with pytest.raises(ValueError, match="对应"):
        window_data([tmp_path], "account", "previous")


@pytest.mark.parametrize("momentum,volatility", [(0.5, 0.0), (0.0, 0.5)])
def test_bear_ranking_is_identical_on_closed_history_and_replay(momentum, volatility):
    from dataclasses import replace

    from sim.adaptive import normalized
    from sim.portfolio_policy import bear_portfolio, overlay

    v = view()
    p = replace(v.panel, symbols=("BTCUSDT", *v.panel.symbols[1:]))
    cfg = dict(symbol="BTCUSDT", days=200, loss=0.15, count=4, lookback=672, stride=6, check=72)
    cfg["ranking"] = dict(period=336, momentum=momentum, volatility=volatility)
    features = net_rate.factors(p)
    selected = bear_portfolio(features, cfg)
    scores = normalized(features["skew", 672]) + momentum * normalized(features["momentum_carry", 336])
    scores += volatility * normalized(features["risk", 336])
    np.testing.assert_array_equal(selected, net_rate.weights(scores, 1, "short", 4))
    raw = np.zeros_like(p.close)
    reference = p.close[:, 0] * 2.0
    model = dict(market_cycle=cfg)
    target, step, _, weak, _ = overlay(p, raw, 6, 1000, 1, model, reference)
    assert weak[998:].all() and step == 6
    for i in (998, 1004, 1070, 1196):
        cut = p.cut(0, (i + 1) * 3600)
        expected = bear_portfolio(net_rate.factors(cut), cfg)[-1]
        np.testing.assert_array_equal(target[i], expected)
        np.testing.assert_array_equal(target[i + 5], expected)



def test_cross_year_reference_and_size_checks_use_each_year_of_the_archive(tmp_path):
    from microstructure.watch import atomic_json
    from sim.basket import timestamp, utc
    from sim.execution_replay import past_close, review_sizes

    roots = {}
    begin = timestamp("2025-12-31T20:00:00Z")
    grid = np.arange(begin, begin + 8 * 3600, 3600)
    fills = []
    for k, year in enumerate((2025, 2026)):
        root = tmp_path / str(year)
        roots[year] = root
        root.mkdir()
        first = begin + k * 4 * 3600
        contract = dict(tick=0.01, step=0.1 + 0.1 * k, minimum=0.1, notional=5, delivery=timestamp("2030-01-01"))
        atomic_json(root / "pool.json", {"meta": {"A": contract}})
        atomic_json(root / "bars.json", {"A": {"start": first, "end": first + 3 * 3600}})
        bars = np.tile(100 + 4 * k + np.arange(4), (4, 1))
        np.savez_compressed(root / "panel.npz", s0_price=bars * 10**9, s0_volume=bars[:2], s0_carry=np.zeros(4))
        fills.append([utc(first), "A", contract["step"], 100.0])
        fills.append([utc(first + 3600), "A", -contract["step"], 101.0])
    np.testing.assert_array_equal(past_close(roots, "A", grid), np.arange(100.0, 108.0))
    with pytest.raises(ValueError, match="时间轴"):
        past_close(roots, "A", np.delete(grid, 3))
    assert review_sizes(roots, fills) == 0
    fills[-1][2] = -0.1
    with pytest.raises(ValueError, match="精度"):
        review_sizes(roots, fills)


def test_archived_depth_retains_both_sides_when_position_size_changes(tmp_path):
    import hashlib

    from microstructure.rate_depth import extract
    from sim.basket import timestamp
    from sim.execution_prices import SampledPrices

    path = tmp_path / "levels.zip"
    stamp = "2026-01-02T03:00:00Z"
    rows = []
    for delta in (0, 60, 180):
        when = pd.Timestamp(stamp) + pd.Timedelta(seconds=delta)
        for band, volume, price in ((0.2, 5, 101), (-0.2, 4, 99), (0.4, 15, 104), (-0.4, 13, 96)):
            rows.append((when.isoformat(), band, volume, volume * price))
    table = pd.DataFrame(rows, columns=["timestamp", "percentage", "depth", "notional"])
    table.to_csv(path, compression="zip", index=False)
    order = extract(path, [("cycle", stamp, "BTCUSDT", 6.0, 100.0)])
    assert order[0]["slots"]["0"]["px"] == 104
    cache = SampledPrices()
    cache.add(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), orders=order))
    for lag in (0, 60, 180):
        for size, px in ((4, 101), (8, 104), (-4, 99), (-8, 96)):
            assert cache.get(timestamp(stamp), "BTCUSDT", size, lag) == (px, timestamp(stamp) + lag, "book")
        assert cache.get(timestamp(stamp), "BTCUSDT", -14, lag) is None



def test_public_mark_archive_validates_timestamp_and_highs(tmp_path):
    from zipfile import ZipFile

    from microstructure.mark_prices import decode, validate
    from sim.basket import timestamp

    midnight = timestamp("2026-07-08")
    rows = ["open_time,open,high,low,close,volume"]
    rows.extend(f"{(midnight + t * 60) * 1000},10,12,9,11,0" for t in range(1440))
    path = tmp_path / "prices.zip"
    with ZipFile(path, "w") as z:
        z.writestr("sample.csv", "\n".join(rows))
    prices = decode(path, midnight)
    assert prices.shape == (1440, 6) and prices[-1, 0] == midnight + 86340
    with pytest.raises(ValueError, match="时段"):
        decode(path, midnight + 60)
    prices[77, 2] = 9.5
    with pytest.raises(ValueError, match="高低点"):
        validate(prices, midnight)


def test_limit_on_rally_uses_observable_highs_and_caps_all_shorts_together():
    from sim.portfolio_policy import overlay
    from sim.exposure_guard import limit_reversal

    p = view().panel
    p.high[:] = 100
    p.close[:] = 100
    p.close[998:, :2] = 20
    p.close[999:, :2] = 10
    raw = np.zeros_like(p.close)
    raw[:, :2] = -0.25
    raw[:, 2] = 0.25
    rule = dict(period=72, check=6, contract_loss=0.75, portfolio_loss=0.75)
    model = dict(short_guard=rule)
    weights, interval, _, _, flags = overlay(p, raw, 6, 1000, 1, model, None)
    assert interval == 6 and not flags[997].any()
    np.testing.assert_array_equal(flags[998], np.arange(20) < 2)
    assert weights[998, 0] == pytest.approx(-0.75 / 8)
    assert weights[1003, 0] == weights[998, 0]
    assert weights[1004, 0] == pytest.approx(-0.75 / 18)
    np.testing.assert_array_equal(weights[:, 2], raw[:, 2])
    assert weights[1076, 0] == pytest.approx(-0.75 / 18)
    independent = limit_reversal(p, raw, 1000, 1, dict(rule, contract_loss=0.1))
    assert independent[998, 0] == pytest.approx(-0.025)
    with pytest.raises(ValueError, match="损失比例"):
        limit_reversal(p, raw, 1000, 1, dict(rule, portfolio_loss=0.0))


def test_blended_weights_are_netted_and_obey_the_aggregate_limit():
    from sim.portfolio_policy import blend

    primary = np.zeros((3, 20))
    hedge = np.zeros_like(primary)
    primary[:, :4] = -0.25
    hedge[0, :2] = 0.25
    hedge[0, 4:6] = -0.25
    hedge[1] = -primary[1]
    result = blend(primary, hedge, 0.5)
    assert np.all(np.abs(result).sum(axis=1) <= 1.0)
    assert np.all(np.abs(result) <= 0.25)
    np.testing.assert_array_equal(result[0], np.r_[np.zeros(2), np.full(4, -0.25), np.zeros(14)])
    assert not result[1].any()
    np.testing.assert_array_equal(result[2], primary[2] * 0.5)
    with pytest.raises(ValueError, match="分配比例"):
        blend(primary, hedge, 1.0)


@pytest.mark.parametrize("confirm_entries", [False, True])
@pytest.mark.parametrize(
    "adaptive,spacing,relative",
    [(False, None, False), (True, None, False), (True, 6, False), (True, 12, False), (True, 6, True)],
)
def test_frozen_portfolio_and_independent_rolling_inputs_reach_identical_target(
    adaptive, spacing, relative, confirm_entries
):
    from dataclasses import replace

    from sim.portfolio_policy import bear_portfolio
    from sim.rate_learning import columns, training, fit_ridge
    from sim.ridge_signal import prepare, predict
    from sim.validate_accounts import execution

    market = view()
    p = replace(market.panel, symbols=("BTCUSDT",) + market.panel.symbols[1:])
    market = replace(market, panel=p)
    split = p.cut(0, 960 * 3600)
    sm = replace(market, panel=split, volume=market.volume[:960], live=market.live[:960])
    names, x = columns(split)
    fitted = training(sm, x, 720, 1, 6, 48, 24)
    mean, scale, ridge, _, _ = fit_ridge([fitted], p.time[960], 0.15)
    regressor = dict(terms=names, mean=mean, scale=scale, beta=ridge.coef_[0], intercept=ridge.intercept_[0])
    model = settings(p, False)
    model["neutral"] = dict(model["spec"]["members"][0], share=0.25)
    if adaptive:
        from sim.neutral_share import configure

        sizing = dict(hours=168, clip=0.2, cost_bps=20.0, sensitivity=0.02)
        if spacing:
            sizing["spacing"] = spacing
        model = configure(model, sizing)
    model["spec"]["members"] = [
        dict(base="ridge", regime="mix", filter="squeeze", switch=72, stride=6, entry_hours=6)
    ]
    model["regressor"] = regressor
    model["market_cycle"] = dict(
        symbol="BTCUSDT", days=200, loss=0.15, count=4, lookback=672, stride=6, check=72,
        ranking=dict(period=336, momentum=0.5, volatility=0.0),
    )
    model["short_guard"] = dict(period=72, check=6, contract_loss=0.75, portfolio_loss=0.75)
    if relative:
        from sim.relative_share import configure as add_reference

        rule = dict(base="ridge", regime="all", switch=72, filter="squeeze", stride=6)
        model = add_reference(
            model, dict(hours=72, limit=0.25, cutoff=0.25, net_short=0.05, minimum_risk=1.0, short=rule)
        )
    if confirm_entries:
        from sim.entry_confirmation import configure as confirm

        model = confirm(model)
        with pytest.raises(ValueError, match="尚未启用"):
            confirm(model)
    ref = p.close[:, 0].copy()
    ref[1070:] *= 1.4
    features = net_rate.factors(p)
    data = prepare(p, {"risk_ridge_48": predict(p, regressor)})
    ranking = bear_portfolio(features, model["market_cycle"])
    hedge = net_rate.signals(features, model["neutral"])
    target, stride = execution(market, 1000, 0, 1, model, None, data, ref, ranking, hedge)
    assert stride == 6
    for i in (1000, 1006, 1048, 1072, 1108, 1228):
        past = replace(market, panel=p.cut(0, (i - 1) * 3600), volume=market.volume[: i - 1], live=market.live[: i - 1])
        frozen = rate_live.decide(past, model, 1000 * 3600, i * 3600, ref[: i - 1])
        assert frozen["due"] and frozen["weak"] == (i >= 1072)
        assert ("neutral_share" in frozen) == ("neutral_score" in frozen) == adaptive
        assert ("relative_share" in frozen) == relative
        if relative:
            assert 0 <= frozen["relative_share"] <= 0.25
            assert frozen["relative_source"] in (None, "neutral", "short")
            if i <= 1072:
                assert frozen["relative_share"] == 0 and frozen["relative_source"] is None
        if adaptive:
            assert 0 <= frozen["neutral_share"] <= 0.5
        np.testing.assert_allclose(list(frozen["weights"].values()), target[i - 2], atol=1e-12)



@pytest.mark.parametrize("lag", [1, 2])
def test_short_candidates_use_two_scores_only_for_new_entries(lag):
    from sim.adaptive import normalized
    from sim.entry_confirmation import configure
    from sim.portfolio_policy import bear_portfolio

    data = view()
    market = data.panel
    model = dict(
        market_cycle=dict(
            lookback=672, count=4, stride=6,
            ranking=dict(period=336, momentum=0.5, volatility=0.0),
        )
    )
    factors = net_rate.factors(market)
    cycle = configure(model)["market_cycle"]
    signals = bear_portfolio(factors, cycle).select(1000, lag)
    prior = bear_portfolio(factors, model["market_cycle"])
    score = normalized(normalized(factors["skew", 672]) + 0.5 * normalized(factors["momentum_carry", 336]))
    retained = set()
    changed = 0
    for row in range(1000 - 1 - lag, len(signals), 6):
        pairs = [
            (x if j in retained or not retained else max(x, score[row - 6, j]), j)
            for j, x in enumerate(score[row])
        ]
        retained = {j for _, j in sorted(pairs)[:4]}
        assert set(np.flatnonzero(signals[row])) == retained
        assert signals[row].sum() == -1.0
        changed += int(not np.array_equal(signals[row], prior[row]))
    assert changed > 0
    assert "entry_confirmation" not in model["market_cycle"]


def test_position_archives_must_include_earliest_lagged_input_and_skip_delisted_days(tmp_path):
    from contextlib import closing
    import sqlite3

    from sim.position_study import check_archives, required_archives

    sample = view()
    sample.live[960:, 0] = False
    needed = required_archives(sample, 960, 1)
    assert ("X0", 960 * 3600) not in needed and ("X1", 960 * 3600) in needed
    earliest = ("X1", 792 * 3600 - 86400)
    assert earliest in needed
    path = tmp_path / "observations.sqlite3"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE readings(symbol TEXT,day INTEGER)")
        conn.executemany("INSERT INTO readings VALUES (?,?)", sorted(needed - {earliest}))
    with pytest.raises(ValueError, match="尚未处理"):
        check_archives(sample, 960, 1, path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO readings VALUES (?,?)", earliest)
    check_archives(sample, 960, 1, path)


def test_intraday_restart_charges_both_months_and_keeps_short_final_windows():
    from dataclasses import replace

    from sim.basket import timestamp
    from sim.entry_windows import scan, summary
    from sim.validate_accounts import TradingMonth

    market = view()
    panel = market.panel
    panel.close[:] = 100.0
    panel.open[:] = 100.0
    first = len(panel.time) - 24
    begin = timestamp("2025-12-31")
    end = begin + 2 * 86400
    model = settings(panel, False)
    fixed = np.zeros_like(panel.close)
    fixed[:, 0] = 0.25
    monthly = []
    for left in (begin, begin + 86400):
        grid = panel.time - panel.time[first] + left
        sample = replace(market, panel=replace(panel, time=grid))
        monthly.append(TradingMonth(
            left, left + 86400, sample, first, {"fixed": model}, {"fixed": fixed},
            None, {}, {}, {}, {},
        ))
    spans = [1, 6, 24]
    dates, pnl, dd = scan(monthly, {"fixed": model}, 22, spans)
    assert list(dates) == [begin + 22 * 3600, end - 2 * 3600]
    initial = rate_fit.simulate(
        market, fixed, first + 22, 48, 10000., 10000., ExecutionCosts(4, 1, 5), 1, 0.005
    )[0]
    later = rate_fit.simulate(
        market, fixed, first, 48, 10000. + initial.sum(), 10000., ExecutionCosts(4, 1, 5), 1, 0.005
    )[0]
    assert pnl[0, 0, 0, 0] == pytest.approx(initial[0]) and initial[0] < 0
    assert pnl[0, 0, 0, 1] == pytest.approx(initial.sum() + later[:4].sum())
    assert pnl[0, 0, 0, 2] == pytest.approx(initial.sum() + later[:22].sum())
    assert np.isnan(pnl[1, 0, :, 1:]).all()
    assert pnl[0, 0, 1, 0] < pnl[0, 0, 0, 0]
    table = summary(dates, pnl, dd, ["fixed"], spans, begin, end)
    assert [r[4] for r in table] == [2, 1, 1]
    assert table[-1][6] == pytest.approx(pnl[0, 0, 0, 2] / 24)
    with pytest.raises(ValueError, match="持有期"):
        scan(monthly, {"fixed": model}, 22, [1, 1])


def test_broad_selloff_reduces_only_observed_net_shorts_at_the_next_rebalance():
    from sim.market_recovery import reduce_shorts
    from sim.portfolio_policy import overlay

    p = view().panel
    p.close[:] = 100.0
    p.close[990:999, :17] = np.linspace(98, 82, 9)[:, None]
    p.close[990:999, 17:] = 102.0
    rule = dict(period=24, check=6, volatility_hours=168, floor=0.005, deviations=2., rising_share=.15, net_short=.25)
    positions = np.zeros_like(p.close)
    positions[:, :3] = -0.25
    positions[:, -1] = .25
    cut, cadence, _, _, flags = overlay(p, positions, 6, 1000, 1, {"selloff": rule}, None)
    assert cadence == 6 and flags[998].sum() == 3
    assert np.allclose(cut[998:1004].sum(axis=1), 0.) and cut[998, -1] == 0.25
    np.testing.assert_array_equal(cut[1004], positions[1004])
    history = p.cut(0, 999 * 3600)
    np.testing.assert_allclose(reduce_shorts(history, positions[:999], rule, 1000, 1)[-1], cut[998])
    modest = positions.copy()
    modest[:, 0] = 0.
    np.testing.assert_array_equal(reduce_shorts(p, modest, rule, 1000, 1), modest)
    p.close[998, 16] = 101.0
    np.testing.assert_array_equal(reduce_shorts(p, positions, rule, 1000, 1)[998], positions[998])
    with pytest.raises(ValueError, match="阈值"):
        reduce_shorts(p, positions, dict(rule, deviations=0.), 1000, 1)


def test_price_curve_limit_retains_the_crossing_trade_and_only_requested_delays(tmp_path):
    import hashlib
    from sim.basket import timestamp
    from sim.execution_prices import SampledPrices
    from microstructure.rate_tape import extract_samples, extract_window

    point = "2026-03-11T12:00:00Z"
    first = timestamp(point)
    market = pd.DataFrame(
        [(first * 1000 + i * 1000, 100, 100 + i, False) for i in range(190)],
        columns=["transact_time", "quantity", "price", "is_buyer_maker"],
    )
    path = tmp_path / "orders.zip"
    market.to_csv(path, compression="zip", index=False)
    orders = [["a", point, "X", 3.0, 100.0]]
    sample = extract_samples(path, orders, 0.05, 30, [0], 600.0)
    assert set(sample[0]["slots"]) == {"0"}
    assert len(sample[0]["slots"]["0"]["curve"]) == 2
    full = extract_window(path, orders, 0.05, 30)
    assert set(full[0]["slots"]) == {"0", "60", "180"}
    cache = SampledPrices()
    cache.add(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), orders=sample))
    assert cache.get(first, "X", 7.0, 0) == ((5 * 100 + 2 * 101) / 7, first + 1, "tape")
    assert cache.get(first, "X", 11, 0) is None and cache.get(first, "X", 3.0, 60) is None
    orders[0][3] = 17.0
    bigger = extract_samples(path, orders, 0.05, 30, [60], 200.0)
    assert len(bigger[0]["slots"]["60"]["curve"]) == 4
    with pytest.raises(ValueError, match="延迟"):
        extract_samples(path, orders, 0.05, 30, [0, 0], 200.0)


def test_public_aggregate_timestamps_within_two_seconds_remain_in_their_hour():
    from io import BytesIO
    from zipfile import ZipFile

    from microstructure.positioning import FIELDS, decode

    def packet(seconds):
        content = "create_time,symbol," + ",".join(FIELDS)
        content += f"\n1970-01-01 02:00:{seconds:02d},X,10,20,1,2,3,4"
        buf = BytesIO()
        with ZipFile(buf, "w") as file:
            file.writestr("positions.csv", content)
        return buf.getvalue()

    frame, count = decode(packet(2), "X", 0)
    assert count == 1 and frame[24, 0] == 10 and np.isnan(frame[23]).all()
    with pytest.raises(ValueError, match="日期或时间"):
        decode(packet(59), "X", 0)


def test_common_period_costs_split_existing_inventory_execution_funding_and_reserve(tmp_path):
    import csv
    import io
    from fastapi.testclient import TestClient

    from microstructure.watch import atomic_json
    from sim import book_receipt, paper
    from sim.attribution import compare
    from web.monitor import create_app

    config = settings(view().panel, False)
    name = config["spec"]["symbols"][0]
    folder = tmp_path / "fresh"
    folder.mkdir()
    (tmp_path / "depth").mkdir()
    state = paper.new_account(config, "test", 3600)
    prices = {name: (100., 99.99, 100.01)}
    costs = state["scenario"]["costs"]
    paper.record_hour(state, 3600, prices, books={})
    stamp = 3600005
    level = dict(bids=[[99.99, 20]], asks=[[100.01, 20]], E=stamp)
    fill = paper.book_fill(state["positions"][name], name, 5., .05, level, costs, stamp)
    fill["book_sha256"] = book_receipt.save(folder, 3600, name, stamp, level, {})
    state["trades"].append(fill)
    for end, value in [(7200, 105.), (10800, 110.)]:
        if end == 10800:
            state["positions"][name]["cash"] -= 0.5
            state["charges"].append(dict(time=7200, amounts={name: 0.5}))
        closing = dict(bids=[[value-0.01, 20]], asks=[[value+0.01, 20]], received=end * 1000 - 100)
        atomic_json(tmp_path / "depth" / f"{end}.json", {name:closing})
        paper.record_hour(state, end, prices, books={name:closing})
    atomic_json(folder / "paper.json", state)
    summary, details = compare(tmp_path, ["fresh"], 7200, 10800)
    assert len(details) == 20 and summary[0][6] == 25.0
    assert summary[0][10] == 0.5 and summary[0][4] == 0
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/api/costs.csv")
        assert response.status_code == 200
        rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
        assert len(rows) == 2 and float(rows[1][6]) == pytest.approx(50.)
        assert float(rows[1][7]) > 0 and float(rows[1][9]) > 0
        assert float(rows[1][-2]) == pytest.approx(sum(x["pnl"][name] for x in state["hours"]))
        detail = client.get("/api/costs.csv?group=fresh").content.decode("utf-8-sig")
        assert len(list(csv.reader(io.StringIO(detail)))) == 21
        assert client.get("/api/costs.csv?group=other").status_code == 404
        fill.pop("book_sha256")
        atomic_json(folder / "paper.json", state)
        raw = client.get("/api/costs.csv").content.decode("utf-8-sig")
        partial = list(csv.reader(io.StringIO(raw)))[1]
        assert partial[5] == "1" and partial[6:8] == ["", ""]
        assert float(partial[-2]) == pytest.approx(float(rows[1][-2]))
        state["hours"][1]["invalid"] = True
        atomic_json(folder / "paper.json", state)
        assert client.get("/api/costs.csv").status_code == 409


def test_direction_fit_requires_a_prior_month_and_preserves_closed_forecasts():
    from dataclasses import replace

    from sim.basket import utc
    from sim.direction_model import indicators, labels, scored
    from sim.rate_learning import fit_ridge

    v = view()
    p = replace(v.panel, symbols=("BTCUSDT", *v.panel.symbols[1:]))
    v = replace(v, panel=p)
    cutoff = 720
    past = p.cut(0, cutoff*3600)
    prior = replace(v, panel=past, volume=v.volume[:cutoff], live=v.live[:cutoff])
    config = dict(history=12, horizon=6, embargo=24, lag=1, stride=6, penalty=.5)
    terms, x = indicators(past)
    block = labels(prior, 460, config, x)
    assert block.end <= (cutoff - 24)*3600
    mean, scale, fit, _, _ = fit_ridge([block], cutoff*3600, .5)
    month = utc(1000*3600)[:7]
    params = dict(
        symbols=list(p.symbols), terms=terms, mean=mean, scale=scale, beta=fit.coef_.ravel(),
        bias=float(np.ravel(fit.intercept_)[0]), end=utc(block.end),
    )
    state = settings(p, False)
    state["spec"]["members"] = [dict(factor="skew", lookback=672, direction=1, mode="short", k=4, stride=6)]
    state["direction"] = dict(months={month:params}, config=config, threshold=.35, net_short=.25)
    all_scores = scored(p, state, 1000*3600, 1)["direction_score"]
    frozen = replace(v, panel=p.cut(0, 999*3600), volume=v.volume[:999], live=v.live[:999])
    plan = rate_live.allocate(frozen, state, 1000*3600, 1000*3600)
    assert plan["direction_score"] == pytest.approx(all_scores[998], abs=1e-10)
    assert plan["direction_long"] == bool(all_scores[998] > .35)
    params.update(beta=np.zeros(len(terms)), bias=.5)
    switched = rate_live.allocate(frozen, state, 1000*3600, 1000*3600)
    assert switched["direction_long"] and switched["stride"] == 6
    np.testing.assert_allclose(list(switched["weights"].values()), .05)
    params["end"] = utc(800*3600)
    with pytest.raises(ValueError, match="方向标签"):
        scored(p, state, 1000*3600, 1)


def test_direction_priority_only_overrides_the_selloff_if_both_rules_fire():
    from sim.portfolio_policy import apply_policy

    p = view().panel
    p.close[:] = 100.
    p.close[990:999,:] = np.linspace(98,82,9)[:,None]
    exposure = np.zeros_like(p.close)
    exposure[:, :4] = -0.25
    direction = dict(config=dict(stride=6), threshold=0.35, net_short=0.25)
    rule = dict(period=24, check=6, volatility_hours=168, floor=.005, deviations=2., rising_share=.15, net_short=.25)
    params = dict(direction=direction, direction_score=np.full(len(p.time),0.45), selloff=rule)
    ordinary = apply_policy(p, exposure, 6, 1000, 1, params, None, None, None)
    assert not ordinary[0][998].any()
    direction["before_selloff"] = True
    priority = apply_policy(p, exposure, 6, 1000, 1, params, None, None, None)
    np.testing.assert_allclose(priority[0][998], 0.05)
    assert not priority[4][998].any()
    params["direction_score"][998] = .2
    below = apply_policy(p, exposure, 6, 1000, 1, params, None, None, None)
    assert not below[0][998].any() and below[4][998].sum()==4
    np.testing.assert_allclose(below[0][1004],0.05)


def test_dashboard_reads_position_limits_from_the_bound_model_only(tmp_path):
    import hashlib
    from microstructure.watch import atomic_json
    from web.monitor import strategy_parameters

    model = settings(view().panel, False)
    model["short_guard"] = dict(period=72, check=6, contract_loss=0.2, portfolio_loss=0.4)
    model["neutral"] = dict(share=0.34)
    model["direction"] = dict(
        threshold=0.21, net_short=0.25, before_selloff=True,
        config=dict(stride=6, horizon=6), months={"2025-12": {"beta": [11]}}
    )
    model["reinvest"] = True
    path = tmp_path / "model.json"
    atomic_json(path, model)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    summary = strategy_parameters(path, digest, path.stat().st_mtime_ns)
    assert summary["neutral"] == 0.34 and summary["reinvest"]
    assert summary["limits"]["contract_loss"] == 0.2
    assert summary["signal"]["first"] and summary["signal"]["threshold"] == 0.21
    assert "months" not in summary["signal"]
    assert strategy_parameters(path, "unknown", path.stat().st_mtime_ns) is None


@pytest.mark.parametrize("lag", [1, 2])
def test_neutral_weight_uses_only_completed_horizons_and_charges_after_open(lag):
    from sim.neutral_share import allocation, configure

    frame = view().panel
    frame.funding[::8] = frame.open[::8] * np.linspace(-0.004, 0.002, 20)
    params = dict(hours=168, clip=0.2, cost_bps=20.0, sensitivity=0.02)
    model = settings(frame, False)
    model["lag_hours"] = lag
    model["neutral"] = dict(model["spec"]["members"][0], share=0.25)
    leg = configure(model, params)["neutral"]
    raw = net_rate.signals(net_rate.factors(frame), leg)
    exposure, fraction, scores, spacing = allocation(frame, raw, 960, lag, leg)
    assert spacing == 48
    assert "adaptive" not in model["neutral"]
    for entry in range(960, 1330, 48):
        cutoff = entry - 1 - lag
        values = []
        for end in range(cutoff - 167, cutoff + 1):
            start = end - 47
            price = frame.open[start]
            cost = frame.funding[start + 1 : end + 1].sum(axis=0)
            change = (frame.close[end] - price - cost) / price
            values.append(raw[start - 1 - lag] @ np.clip(change, -0.2, 0.2) - 0.002)
        expected = np.mean(values)
        np.testing.assert_allclose(exposure[cutoff], raw[cutoff] * fraction[cutoff, 0], atol=1e-13)
        np.testing.assert_allclose(scores[cutoff : cutoff + 48], expected, atol=1e-12)
        np.testing.assert_allclose(
            fraction[cutoff : cutoff + 48, 0], 0.25 * (1 + np.clip(expected / 0.02, -1, 1)), atol=1e-12
        )
    with pytest.raises(ValueError, match="观测时间不足"):
        allocation(frame, raw, 500, lag, leg)
    with pytest.raises(ValueError, match="阈值无效"):
        configure(model, dict(params, sensitivity=float("nan")))
    with pytest.raises(ValueError, match="基准占比"):
        configure(dict(model, neutral=dict(model["neutral"], share=0.51)), params)



def test_rolling_replays_preserve_complete_windows_and_balance_months():
    from sim.basket import timestamp
    from sim.start_dates import starts, distribute

    windows = list(starts(timestamp("2022-01-01"), timestamp("2026-12-01"), [1, 3, 6, 12]))
    parts = distribute(windows, 4)
    assert len(parts) == 4 and len(windows) == 218
    assert sorted(item for partition in parts for item in partition) == sorted(windows)
    workload = [sum(months for months, _, _ in block) for block in parts]
    assert max(workload) - min(workload) <= 1
    assert distribute(windows[:1], 4) == [windows[:1]]
    with pytest.raises(ValueError, match="进程数"):
        distribute(windows, 0)


@pytest.mark.parametrize("spacing", [6, 12, 24, 48])
def test_staggered_shares_price_each_elapsed_signal_at_its_own_cutoff(spacing):
    from sim.neutral_share import allocation, configure

    frame = view().panel
    raw = net_rate.signals(net_rate.factors(frame), settings(frame, False)["spec"]["members"][0])
    model = settings(frame, False)
    model["neutral"] = dict(model["spec"]["members"][0], share=0.25)
    params = dict(hours=168, clip=0.2, cost_bps=20.0, sensitivity=0.02)
    plain = configure(model, params)["neutral"]
    leg = configure(model, dict(params, spacing=spacing))["neutral"]
    exposure, fraction, scores, step = allocation(frame, raw, 960, 1, leg)
    assert step == spacing
    pieces = [allocation(frame, raw, 960 - offset, 1, plain) for offset in range(0, 48, spacing)]
    for i, observed in enumerate((exposure, fraction, scores)):
        independent = np.mean([p[i] for p in pieces], axis=0)
        np.testing.assert_allclose(observed[958:], independent[958:], atol=1e-12)
    with pytest.raises(ValueError, match="分批调仓间隔"):
        configure(model, dict(params, spacing=7))
    with pytest.raises(ValueError, match="观测时间不足"):
        allocation(frame, raw, 553, 1, leg)



@pytest.mark.parametrize("extra,trigger", [(0.0, False), (np.spacing(0.25), False), (1.0e-9, True)])
def test_roundoff_at_net_short_threshold_does_not_invert_positions(extra, trigger):
    from sim.portfolio_policy import apply_policy

    p = view().panel
    p.close[:] = 100.0
    p.close[990:999, :] = np.linspace(98, 82, 9)[:, None]
    exposure = np.zeros_like(p.close)
    exposure[:, 0] = -0.125
    exposure[:, 1] = -0.125 - extra
    direction = dict(config=dict(stride=6), threshold=0.35, net_short=0.25)
    selloff = dict(period=24, check=6, volatility_hours=168, floor=0.005, deviations=2.0,
                   rising_share=0.15, net_short=0.25)
    for policy, expected in (
        (dict(selloff=selloff), 0.0),
        (dict(direction=direction, direction_score=np.full(len(p.time), 0.42)), 0.05),
    ):
        chosen, *_ = apply_policy(p, exposure, 6, 1000, 1, policy, None, None, None)
        np.testing.assert_allclose(chosen[998], expected if trigger else exposure[998], atol=1e-15)


@pytest.mark.parametrize("lag", [1, 2])
def test_relative_share_compares_independent_books_only_after_closed_hours(lag):
    from dataclasses import replace

    from sim.directional import hold
    from sim.relative_share import configure
    from sim.validate_accounts import execution

    data = view()
    p = data.panel
    base = settings(p, False)
    leg = dict(base["spec"]["members"][0], share=0.25)
    leg["adaptive"] = dict(hours=168, clip=0.2, cost_bps=20.0, sensitivity=0.02, spacing=6)
    base["neutral"] = leg
    base["spec"]["members"] = [dict(factor="skew", lookback=672, direction=1, mode="short", k=4, stride=6)]
    base["short_guard"] = dict(period=72, check=6, contract_loss=0.75, portfolio_loss=0.75)
    base["lag_hours"] = lag
    base["reinvest"] = True
    config = dict(hours=72, limit=0.25, cutoff=0.25, net_short=0.05, minimum_risk=1.0)
    candidate = configure(base, config)
    assert "relative_share" not in base
    features = net_rate.factors(p)
    neutral = net_rate.signals(features, leg)
    raw = net_rate.signals(features, base["spec"]["members"][0])
    original, step = execution(data, 1000, 0, lag, base, raw, None, None, None, neutral)
    alternate, stride = execution(data, 1000, 0, lag, candidate, raw, None, None, None, neutral)
    assert step == stride == 6
    isolated = hold(neutral, 1000, lag, 48)
    costs = ExecutionCosts(**candidate["scenario"]["costs"])
    a = rate_fit.simulate(data, original, 1000, 6, 10000.0, 10000.0, costs, lag, 0.005)[0]
    b = rate_fit.simulate(data, isolated, 1000, 48, 10000.0, 10000.0, costs, lag, 0.005)[0]
    changed = 0
    for i in range(1000, 1400, 6):
        cutoff = i - lag - 1
        observed = cutoff - 1000 + 1
        score = 0.0
        if observed >= 72:
            gains = (b - a)[observed - 72 : observed]
            score = sum(gains) / np.sqrt(max(1.0, sum(gains**2)))
        expected = 0.0
        if original[cutoff].sum() < -0.05:
            expected = 0.25 * np.clip(score - 0.25, 0, 1)
        after = (1 - expected) * original[cutoff] + expected * isolated[cutoff]
        np.testing.assert_allclose(alternate[cutoff], after, atol=1e-12)
        if expected > 0:
            changed += 1
        if i not in (1000, 1072, 1078, 1198, 1354) and not (expected > 0 and changed <= 2):
            continue
        prefix = replace(
            data, panel=p.cut(0, (i - lag) * 3600), volume=data.volume[: i - lag], live=data.live[: i - lag]
        )
        choice = rate_live.decide(prefix, candidate, 1000 * 3600, i * 3600, None)
        assert choice["relative_score"] == pytest.approx(score, abs=1e-10)
        assert choice["relative_share"] == pytest.approx(expected, abs=1e-10)
        np.testing.assert_allclose(list(choice["weights"].values()), after, atol=1e-12)
    assert changed > 0
    with pytest.raises(ValueError, match="比较区间"):
        configure(base, dict(config, hours=0))
    with pytest.raises(ValueError, match="调仓幅度"):
        configure(base, dict(config, limit=1.1))
