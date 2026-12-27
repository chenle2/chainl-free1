import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from microstructure.history import closed_rows
from microstructure.watch import atomic_json, collect, open_db
from sim import basket, paper, signals
from sim.engine import ExecutionCosts
from web.monitor import create_app


def series(n):
    rng = np.random.default_rng(768)
    prices = 100 * np.exp(rng.normal(0.0, 0.007, size=(n + 1, 20)).cumsum(axis=0))
    o = prices[:-1]
    c = prices[1:]
    return basket.Panel(
        tuple(f"A{j}USDT" for j in range(20)),
        np.arange(n) * 3600,
        3600,
        o,
        np.maximum(o, c) + 0.1,
        np.minimum(o, c) - 0.1,
        c,
        np.ones_like(c),
        rng.uniform(0, 1, c.shape),
        np.zeros_like(c),
        np.full(20, 0.01),
    )


def model(p):
    return dict(
        spec=dict(
            kind="rule",
            key="b12",
            direction=1,
            common_weight=1.0,
            threshold=1.25,
            symbols=list(p.symbols),
            seconds=3600,
        ),
        scenario=asdict(basket.scenario_for(p, 500.0, ExecutionCosts(4.0, 1.0, 5.0))),
    )


def quotes(names, stamp):
    return {s: (100.0 - i, 99.9 - i, 100.1 - i, 20.0, 20.0, stamp) for i, s in enumerate(names)}


def test_no_future_signal_or_fill():
    panel = series(1200)
    cfg = model(panel)["spec"]
    truncated = panel.cut(0, 900 * 3600)
    for spec in [
        cfg,
        dict(
            cfg, kind="adaptive", indicator="relative", lookback=72, ranking=True, rebalance=24, threshold=0.5
        ),
    ]:
        s = signals.targets(panel, spec)
        assert np.array_equal(s[:900], signals.targets(truncated, spec))
    target = np.zeros_like(panel.close, dtype=int)
    target[50:] = 1
    scenario = basket.scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    ledger = basket.replay(panel, target, scenario, 1, basket.rates(panel, scenario))
    assert ledger.fills[52].all() and not ledger.fills[:52].any()
    assert not ledger.change[:52].any()
    expected = 500 * (panel.close[-1] / panel.open[52] * (1 - 0.0008) - 1 - 0.0008)
    assert np.allclose(expected, ledger.change.sum(axis=0))


def test_hour_threshold_requires_same_symbols_and_contiguous_hours():
    returns = np.ones((8, 20))
    returns[0, 0:2] = -1
    returns[1, 2:4] = 0
    returns[2, 4:6] = np.nan
    returns[3, 6:8] = -1
    counts, total = basket.positive_streaks(returns, 5)
    assert total.tolist() == [0, 0, 0, 0, 12, 14, 16, 18]
    assert counts[-1, 0] == 7
    stamps = np.arange(1, 26) * 300
    clock, blocks = basket.blocks(np.ones((25, 20)), stamps, 3600, 300)
    assert clock.tolist() == [3600]
    assert blocks.shape == (1, 20) and (blocks[0] == 12).all()


def test_real_cash_and_liquidation_deduct_both_legs_once():
    p = series(3)
    account = paper.new_account(model(p), "v", 3600)
    s = p.symbols[0]
    rules = dict(minimum=0.001, notional=1.0, step=0.001)
    book = dict(asks=[["101", "2"], ["102", "10"]], bids=[["99", "15"]])
    costs = account["scenario"]["costs"]
    pos = account["positions"][s]
    paper.apply_fill(pos, s, 1, book, rules, 500.0, costs, 3601000)
    assert pos["qty"] == 5.0 and pos["entry"] == pytest.approx(101.6 * 1.0001)
    assert paper.apply_fill(pos, s, 1, book, rules, 500.0, costs, 3602000) is None
    charge = [(s, 7200000, 0.0002, 99.0)]
    paper.charge(account, charge)
    paper.charge(account, charge)
    assert pos["funding"] == pytest.approx(0.099)
    mark = paper.liquidation(pos, (100.0, 99.0, 101.0), costs)
    paper.apply_fill(pos, s, 0, book, rules, 500.0, costs, 7205000)
    assert pos["realized"] == pytest.approx(mark)
    assert pos["cash"] == pytest.approx(mark)
    assert pos["qty"] == 0 and pos["fills"] == 2
    with pytest.raises(ValueError):
        paper.executable(book, 20, costs)


def test_restored_account_missing_quote_and_day_boundary(tmp_path):
    p = series(2)
    account = paper.new_account(model(p), "v", 0)
    quotes0 = quotes(p.symbols, 0)
    paper.record_hour(account, 0, quotes0)
    path = tmp_path / "state.json"
    for i in range(1, 25):
        for s in p.symbols[:18]:
            account["positions"][s]["cash"] += 1
            account["positions"][s]["realized"] += 1
        paper.record_hour(account, i * 3600, quotes0)
        atomic_json(path, account)
        account = json.loads(path.read_text())
    assert len(account["hours"]) == 24 and account["hours"][4]["qualified"]
    (day,) = account["days"]
    assert (day["end"], day["pnl"], day["positive"]) == (86400, 432, 18)
    assert day["by_symbol"][p.symbols[0]] == 24
    quotes0.pop(p.symbols[0])
    paper.record_hour(account, 25 * 3600, quotes0)
    assert account["hours"][-1]["invalid"] and not any(account["counts"].values())


def test_frozen_cohort_and_read_only_dashboard(tmp_path: Path):
    p = series(4)
    stamp = time.time_ns() // 1000000
    with closing(open_db(tmp_path / "quotes.sqlite3")) as db:
        current = quotes(p.symbols, stamp)
        assets = {s: dict(base=s[:-4], tick=0.01) for s in current}
        collect(db, tmp_path, "perp", assets, current, stamp - 1, 20)
        current["NEWUSDT"] = (1000.0, 999.0, 1001.0, 5.0, 5.0, stamp)
        assets["NEWUSDT"] = dict(base="NEW", tick=0.1)
        out = collect(db, tmp_path, "perp", assets, current, stamp, 20)
        assert out["ranked"]["perp"][0] == "NEWUSDT"
        assert out["fixed"]["perp"] == list(p.symbols)
    folder = tmp_path / "hour-v1"
    folder.mkdir()
    atomic_json(folder / "paper.json", paper.new_account(model(p), "digest", 3600))
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/healthz").json()["healthy"]
        response = client.get("/api/watch").json()
        assert len(response["rows"]) == len(response["price_rank"]) == 20
        assert response["price_rank"][0]["symbol"] == "NEWUSDT"
        assert response["price_rank"][0]["change"] is None
        assert response["gross"] == response["exposure"] == 0
        atomic_json(folder / "audit.json", dict(model="prior", prior=[], depth={}))
        assert client.get("/api/watch").json()["audit"] is None
        atomic_json(folder / "audit.json", dict(model="digest", prior=[], depth={}))
        assert client.get("/api/watch").json()["audit"]["model"] == "digest"
        assert client.get("/api/watch?group=other").status_code == 404
        overview = client.get("/api/summary.csv")
        assert overview.status_code == 200 and "hour-v1" in overview.content.decode("utf-8-sig")
        assert client.get("/api/hourly.csv?group=other").status_code == 404
        assert "小时净收益" in client.get("/api/hourly.csv?group=hour-v1").content.decode("utf-8-sig")
        assert len(client.get("/api/watch").json()["comparisons"]) == 1
        assert client.post("/api/watch").status_code == 405
        assert "模拟交易" in client.get("/").text


def test_history_never_inserts_incomplete_or_partial_bars():
    rows = [
        [0, 100, 110, 90, 101, 5, 3599999, 500, 5, 1],
        [3600000, 101, 101, 101, 101, 0, 4400000, 0, 0, 0],
        [7200000, 101, 111, 99, 105, 9, 10799999, 999, 18, 4],
    ]
    assert [v[0] for v in closed_rows(rows, 3600, 0, 7200)] == [0]
    assert [v[0] for v in closed_rows(rows, 3600, 0, 10800)] == [0, 7200]


def test_depth_and_limit_cashflow(tmp_path):
    p = series(1)
    account = paper.new_account(model(p), "id", 3600)
    s = p.symbols[0]
    start = 3600
    ticks = {"tick": 0.01, "minimum": 0.01, "step": 0.01, "notional": 5}
    prices = quotes(p.symbols, start * 1000)
    book = dict(bids=[["99.99", "1"], ["99.85", "10"]], asks=[["100.01", "10"]], received=start * 1000 - 1000)
    costs = account["scenario"]["costs"]
    paper.apply_fill(account["positions"][s], s, 1, book, ticks, 500, costs, start * 1000 - 30000)
    (tmp_path / "depth").mkdir()
    atomic_json(tmp_path / "depth" / "3600.json", {s: book})
    paper.record_hour(account, start, prices, books=paper.closing_books(tmp_path, start))
    mark = account["mark"]["nav"][s]
    assert mark < paper.liquidation(account["positions"][s], (100.0, 99.99, 100.01), costs)
    market = dict(rules={s: ticks}, quotes=prices)
    paper.arm_limits(account, dict(boundary=start, take_profit=dict(goal=20, maker_bps=2)), market, prices)
    for seconds, demand in [(299, 10.0), (300, 1.0), (301, 10.0)]:
        ms = (start + seconds) * 1000
        market.update(asof_ms=ms)
        prices[s] = (101.0, 100.9, 101.1, demand, 10.0, ms)
        assert paper.check_limits(account, market) == (seconds == 301)
    assert not paper.check_limits(account, market)
    pos = account["positions"][s]
    assert pos["qty"] == 0 and pos["realized"] == pytest.approx(pos["cash"])
    assert len(account["trades"]) == 1 and pos["fees"] > 0
    paper.record_hour(account, start + 3600, prices, books={})
    assert account["hours"][0]["pnl"][s] == pytest.approx(pos["cash"] - mark)


def test_temporal_overlay_and_entry_accounting():
    from sim.harvest import execute, forecasts

    panel = series(1000)
    truncated = panel.cut(0, 700 * 3600)
    for full, prefix in zip(forecasts(panel), forecasts(truncated)):
        for key in full:
            assert np.array_equal(prefix[key], full[key][:700])
    costs = basket.scenario_for(panel, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    mids = basket.rates(panel, costs)
    side = np.where(panel.open > 100.0, 1, -1)
    zero = np.zeros_like(side, dtype=bool)
    limits = (panel.high, panel.low, zero, zero)
    original = basket.replay(panel, side, costs, 1, mids)
    delayed = np.vstack((zero[:2], side[:-2]))
    active = execute(panel, delayed, ~zero, limits, costs, 2.0, mids)
    assert np.allclose(original.change, active.change)


def test_paid_and_marked_trim_then_reverse():
    panel = series(2)
    m = model(panel)
    account = paper.new_account(m, "id", 3600)
    pos = account["positions"][panel.symbols[0]]

    def trade(side, px, trim):
        book = dict(asks=[[px + 0.01, 100.0]], bids=[[px - 0.01, 100.0]])
        return paper.apply_fill(
            pos,
            "A",
            side,
            book,
            dict(minimum=0.001, step=0.001, notional=1),
            500,
            m["scenario"]["costs"],
            3600000,
            trim=trim,
        )

    first = trade(1, 100.0, False)
    cost = pos["entry"]
    part = trade(1, 150.0, True)
    assert pos["entry"] == cost and pos["qty"] == pytest.approx(3.333)
    assert pos["realized"] == pytest.approx(first["realized"] + part["realized"])
    trade(-1, 140.0, False)
    trade(0, 150.0, False)
    assert pos["cash"] == pytest.approx(pos["realized"])


def test_conditional_profit_accounts_for_mark_and_cost():
    p = series(3)
    acc = paper.new_account(model(p), "id", 3600)
    config = dict(style="fade", threshold=15, min_move=0.01, maker_bps=2.0, net_bps=5, trigger="breadth")
    sig = dict(boundary=3600, conditional=dict(rule=config, side={s: -1 for s in p.symbols}))
    q = quotes(p.symbols, 0)
    paper.apply_condition(acc, sig, q)
    assert not acc["active"]
    q = {k: tuple(x * 1.02 if i < 3 else x for i, x in enumerate(v)) for k, v in q.items()}
    paper.apply_condition(acc, sig, q)
    assert acc["active"]
    paper.record_hour(acc, 3600, q)
    s = p.symbols[0]
    rules = dict(minimum=0.001, step=0.001, tick=0.01, notional=5)
    pos = acc["positions"][s]
    paper.apply_fill(
        pos, s, -1, dict(asks=[[102.1, 10]], bids=[[101.9, 10]]), rules, 500, acc["scenario"]["costs"], 3601000
    )
    market = dict(rules={s: rules}, quotes=q, asof_ms=3920000)
    paper.arm_limits(acc, sig, market, q)
    q[s] = (100.0, 99.9, 100.1, 10.0, 10.0, 3920000)
    assert paper.check_limits(acc, market)
    assert pos["realized"] >= 0.25
    assert pos["realized"] < 0.25 + 0.01 * 5


def test_minute_fills_exclude_first_five_minutes():
    from sim.harvest import hit_prices

    p = series(60)
    p.high[:] = 100
    p.low[:] = 100
    p.volume[:] = 100
    p.high[4] = 105
    p.low[4] = 95
    hourly = series(1)
    hourly.open[:] = 100
    for interval in (60, 300):
        bars = basket.Panel(
            p.symbols,
            p.time[: 3600 // interval],
            interval,
            *[
                getattr(p, k)[: 3600 // interval].copy()
                for k in ("open", "high", "low", "close", "volume", "buy", "funding")
            ],
            p.ticks,
        )
        if interval == 300:
            bars.high[0], bars.high[4] = 105, 100
            bars.low[0], bars.low[4] = 95, 100
        _, _, buy, sell = hit_prices(bars, hourly, 20, 500.0)
        assert not (buy | sell).any()
        bars.high[300 // interval, 0] = 105
        bars.low[300 // interval, 1] = 95
        _, _, buy, sell = hit_prices(bars, hourly, 20, 500.0)
        assert buy[0, 0] and sell[0, 1]
        assert (buy | sell).sum() == 2


def test_continuation_out_of_sample_is_causal():
    from sim.continuation import research

    p = series(96)
    scenario = basket.scenario_for(p, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    rule = dict(style="short", threshold=15, net_bps=5, min_move=0.003, maker_bps=2.0, trigger="breadth")
    sides = {"base": np.ones_like(p.close), "short": -np.ones_like(p.close)}
    sizes = (np.full(20, 0.001), np.full(20, 0.001), np.full(20, 1.0))
    p.open[0] = 100
    p.close[0] = 102

    def check():
        scores, series = research((p, sides, p.high, p.low, sizes), scenario, [rule])
        assert np.isclose(sum(map(sum, series)) / 100, scores[0]["net_pct"])
        return np.array(series)

    previous = check()
    p.high[48:] *= 1.1
    p.close[48:] *= 1.05
    later = check()
    assert np.allclose(previous[:48], later[:48])
    assert not np.allclose(previous[48:], later[48:])
    assert np.allclose(previous[0], 500 * (0.02 - 0.0008 * 2.02))


def test_iso_timestamps_match_the_host_timezone():
    assert basket.timestamp("2026-12-01T00:00:00Z") == basket.timestamp("2026-12-01T08:00:00+08:00")
    assert basket.utc(basket.timestamp("2026-12-01")) == "2026-12-01T00:00:00Z"


def test_fractional_resizing_matches_cash_after_multiple_rebalances():
    from sim.paper import managed_fill

    p = series(5)
    account = paper.new_account(model(p), "demo", 0)
    s = p.symbols[0]
    pos = account["positions"][s]
    rule = dict(step=0.001, minimum=0.001, notional=5.0)
    trades = []
    for index, (weight, price) in enumerate(
        ((0.5, 100.0), (0.8, 102.0), (0.4, 110.0), (-0.4, 98.0), (-1.0, 92.0), (0.0, 88.0))
    ):
        book = dict(asks=[[price + 0.01, 20.0]], bids=[[price - 0.01, 20.0]])
        alloc = dict(weights={s: weight}, threshold=0.15, restore=False)
        trade = managed_fill(pos, s, alloc, book, rule, 500.0, account["scenario"]["costs"], index)
        assert trade is not None
        trades.append(trade)
        assert pos["cash"] + pos["qty"] * pos["entry"] == pytest.approx(pos["realized"], abs=1.0e-8)
    assert pos["qty"] == 0.0
    assert pos["cash"] == pytest.approx(-sum(x["price"] * x["quantity"] + x["fee"] for x in trades))


def test_trade_through_and_order_book_bounds():
    from sim.verify_windows import depth_price, passive, taker

    levels = {
        "buy": [dict(percent=0.2, qty=1, price=100), dict(percent=1, qty=4, price=100.5)],
        "sell": [dict(percent=0.2, qty=2, price=99.0)],
        "time": 5000,
    }
    assert depth_price(levels, 5.0, 0.0001, 0.01, 0.0005) is None
    purchase = depth_price(levels, 2.0, 0.0001, 0.01, 0.0005)
    assert purchase["price"] >= 100.5 and purchase["band"] == 1
    assert depth_price(levels, -1.0, 0.0001, 0.01, 0.0005)["price"] <= 99.0
    t = np.array([60005, 61000, 63000, 90000])
    p = np.array([99.0, 100.0, 99.0, 97.0])
    q = np.array([0.5, 2.0, 2.0, 1.0])
    m = np.array([True, False, True, True])
    match = taker(t, p, q, m, -2.0, 0, 0.0005, 0.001, 0.0003, 0.01)
    assert match["ms"] == 63000 and match["quantity"] == -2.0
    assert passive(t, p, q, m, -2.0, 99.0, 60000, 0.01, 0.0002) is None
    assert passive(t, p, q, m, -2.0, 100.0, 60000, 0.01, 0.0002)["ms"] == 63000


def test_binance_trade_archive_streaming(tmp_path):
    from zipfile import ZipFile
    from microstructure.transactions import select_trades, read_trades, location

    path = tmp_path / "market.zip"
    with ZipFile(path, "w") as store:
        store.writestr(
            "rows.csv",
            "price,quantity,transact_time,is_buyer_maker\n"
            + "10,2,1000,true\n" * 25000
            + "11,1,2000,false\n12,3,3000,true\n",
        )
    out = location(tmp_path, 1, "TEST").with_suffix(".bin")
    out.parent.mkdir(parents=True)
    assert select_trades(path, 1, 3, out) == 25001
    ms, prices, quantities, maker = read_trades(tmp_path, 1, "TEST")
    assert ms[-1] == 2000 and prices[-1] == 11 and quantities[-1] == 1 and not maker[-1]


def test_paired_delay_never_fills_at_decision_time(tmp_path):
    from sim.paired import initialize

    p = series(3)
    setup = model(p)
    path, config, version = initialize(tmp_path, setup, 3600, 60)
    account = json.loads(path.read_text())
    account["pending"] = dict(issued=3500, boundary=3600, side={s: 1 for s in p.symbols}, lag=60)
    paper.advance(tmp_path, path, config, account, 3659, 0)
    assert account["next"] == 3600 and account["mark"] is None and not account["trades"]
    assert initialize(tmp_path, setup, 7200, 60)[2] == version
    assert initialize(tmp_path, setup, 3600, 0)[2] != version


def test_missing_interval_breaks_eligibility_and_csv_reports_it():
    import csv
    import io
    from web.monitor import hourly_csv

    p = series(6)
    account = paper.new_account(model(p), "v", 0)
    snap = quotes(p.symbols, 0)
    paper.record_hour(account, 0, snap)
    for hour in range(1, 8):
        for pos in account["positions"].values():
            pos["cash"] += 0.5
        account["invalid"] = hour == 4
        paper.record_hour(account, 3600 * hour, snap)
    assert not any(h["qualified"] for h in account["hours"])
    rows = list(csv.reader(io.StringIO(hourly_csv(account).decode("utf-8-sig"))))[1:]
    assert len(rows) == 140 and rows[60][4] == "" and rows[-1][6] == ""


def test_tape_replay_and_depth_price_conservation(tmp_path):
    from sim.reconcile import recompute
    import hashlib

    p = series(3)
    config = model(p)
    dest = tmp_path / "control"
    dest.mkdir()
    atomic_json(dest / "model.json", config)
    digest = hashlib.sha256((dest / "model.json").read_bytes()).hexdigest()
    state = paper.new_account(config, digest, 3600)
    symbols = list(p.symbols)
    atomic_json(tmp_path / "quotes.json", dict(fixed={"perp": symbols}))
    book = dict(bids=[[99.5, 10.0]], asks=[[100.5, 20.0]], received=7199000)
    snap = quotes(symbols, 3599000)
    paper.record_hour(state, 3600, snap)
    fill = paper.apply_fill(
        state["positions"][symbols[0]],
        symbols[0],
        1,
        book,
        dict(step=0.01, minimum=0.01, notional=1),
        500,
        config["scenario"]["costs"],
        3601000,
    )
    state["trades"].append(fill)
    (tmp_path / "depth").mkdir()
    atomic_json(tmp_path / "depth" / "7200.json", {symbols[0]: book})
    paper.record_hour(state, 7200, snap, books={symbols[0]: book})
    state["forecasts"] = [dict(boundary=3600, issued=3590, input_end=0)]
    state["next"] = 10800
    atomic_json(dest / "paper.json", state)
    verified = recompute(tmp_path, "control")
    assert verified["valid"] == 1 and verified["last_net"] < 0
    state["hours"][0]["pnl"][symbols[0]] += 0.03
    atomic_json(dest / "paper.json", state)
    with pytest.raises(ValueError, match="小时累计收益"):
        recompute(tmp_path, "control")


def test_activation_does_not_credit_future_bars():
    from sim.continuation import research

    p = series(120)
    cash = basket.scenario_for(p, 500.0, ExecutionCosts(4.0, 1.0, 5.0))
    result = {}
    sides = dict(base=np.ones_like(p.close), short=-np.ones_like(p.close))
    rules = [dict(style="short", threshold=15, min_move=0.035, net_bps=2, maker_bps=2)]
    contract = np.full(20, 0.01), np.full(20, 0.01), np.full(20, 5.0)
    sample = p, sides, p.high, p.low, contract
    weights = np.full_like(p.close, 0.7)
    spec = dict(turn=24, threshold=0.55)
    for start in (48, 72):
        triggered = np.arange(120)[:, None] == start
        _, out = research(sample, cash, rules, triggers=triggered, allocation=(weights, spec))
        result[start] = np.array(out)
    assert np.allclose(result[48][:48], result[72][:48])
    assert not np.allclose(result[48][48:], result[72][48:])


def test_profit_rate_counts_idle_time_and_aligns_live_accounts(tmp_path):
    from web.monitor import comparisons, hour_metrics

    p = series(6)
    acc = paper.new_account(model(p), "id", 0)
    prices = quotes(p.symbols, 0)
    paper.record_hour(acc, 0, prices)
    acc["positions"][p.symbols[0]]["cash"] = 30.0
    paper.record_hour(acc, 3600, prices)
    paper.record_hour(acc, 7200, prices)
    assert hour_metrics(acc)["rate"] == 15.0
    (tmp_path / "early").mkdir()
    atomic_json(tmp_path / "early" / "paper.json", acc)
    late = paper.new_account(model(p), "id", 3600)
    paper.record_hour(late, 3600, prices)
    late["positions"][p.symbols[0]]["cash"] = 1.0
    paper.record_hour(late, 7200, prices)
    (tmp_path / "late").mkdir()
    atomic_json(tmp_path / "late" / "paper.json", late)
    a, b = comparisons(tmp_path, ["early", "late"])
    assert a["group"] == "late" and b["shared_rate"] == 0 and a["shared"] == 1
    acc["positions"][p.symbols[0]]["cash"] = -10.0
    paper.record_hour(acc, 10800, prices)
    assert hour_metrics(acc)["drawdown"] == pytest.approx(100 * 40 / 10030)
    acc["hours"][1]["invalid"] = True
    assert hour_metrics(acc)["rate"] is None
    atomic_json(tmp_path / "early" / "paper.json", acc)
    paper.record_hour(late, 10800, prices)
    atomic_json(tmp_path / "late" / "paper.json", late)
    reports = {r["group"]: r for r in comparisons(tmp_path, ["early", "late"])}
    assert reports["early"]["shared_rate"] is None and reports["late"]["shared"] == 2


def test_worker_group_validates_separate_books_and_keeps_history(tmp_path):
    from sim.paired import initialize

    config = model(series(3))
    first = initialize(tmp_path, config, 3600, 0)[0]
    second = initialize(tmp_path, config, 7200, 60)[0]
    stored = [p.read_bytes() for p in (first, second)]
    names = [(first.parent.name, "auto"), (second.parent.name, "2025-11-15")]
    jobs = paper.accounts(tmp_path, names)
    assert len(jobs) == 2 and jobs[0][1] is None and jobs[1][1] == basket.timestamp("2025-11-15")
    assert [p.read_bytes() for p in (first, second)] == stored
    with pytest.raises(ValueError):
        paper.accounts(tmp_path, names + names[:1])
    state = json.loads(first.read_text())
    state["model"] = "incorrect"
    atomic_json(first, state)
    with pytest.raises(ValueError):
        paper.accounts(tmp_path, names)


def test_calendar_reports_propagate_unsettled_hours_and_match_start_times():
    from sim.live_table import tabulate

    def report(start, values):
        return dict(
            first=basket.utc(start),
            completed=len(values),
            valid=sum(v is not None for v in values),
            hourly_net=values,
            net_valid=sum(v or 0.0 for v in values),
            fills=2,
            positions=1,
            fees=1.0,
            funding=2.0,
            model="frozen",
        )

    accounts = {
        "baseline": report(0, [500.0, 2.0, -4.0]),
        "later": report(3600, [0.0, 20.0]),
        "missing": report(0, [10.0, None, 1.0]),
    }
    rows, sequence = tabulate(accounts, ["baseline", "later"], 10000.0)
    assert rows[0][6:8] == [498.0, 166.0]
    assert rows[0][12:15] == [2, -2.0, -1.0] and rows[1][12:15] == [2, 20.0, 10.0]
    assert rows[2][6] is None and rows[2][14] is None
    assert len(sequence) == 3 and sequence[0][3] is None and sequence[1][3] == 0.0
    accounts["later"]["net_valid"] = 50.0
    with pytest.raises(ValueError, match="累计金额"):
        tabulate(accounts, ["baseline", "later"], 10000.0)
