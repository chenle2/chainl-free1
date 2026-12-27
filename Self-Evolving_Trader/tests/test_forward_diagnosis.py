import csv
import io
import math

import pytest
from fastapi.testclient import TestClient

from microstructure.watch import atomic_json
from sim.action_effect import separate
from sim.basket import utc
from sim.forward_diagnosis import EFFECTS, publish
from sim.forward_report import CANDIDATES, LABELS, publish as rankings
from sim.group_ledger import cohorts, commit, initialize, read, frozen
from sim.live_table import write
from sim.loss_attribution import cycle
from sim.loss_diagnostics import verdict
from sim.paper import new_account
from sim.regime_observation import digest
from sim.trader_cards import make_card, revision, publish_cards
from sim.trader_plans import plan_for
from sim.trader_view import checksum
from web.monitor import create_app

FIRST = 1704067200
END = FIRST + 21600
SYMBOLS = ["BTCUSDT", *(f"PAIR{i}USDT" for i in range(19))]


def records(folder, trial):
    fees = dict(commission=5.0, slippage=1.0, spread=4.0)
    for name in LABELS:
        model = dict(
            experiment=name,
            capital=10000.0,
            asof=utc(FIRST),
            fit_end=utc(FIRST - 86400),
            ranking_end=utc(FIRST - 86400),
            lag_hours=1,
            spec=dict(kind="rate", seconds=3600, symbols=SYMBOLS, members=[dict(mode="long", stride=6)]),
            scenario=dict(notional=10000.0, costs=fees),
        )
        frozen(folder / name / "model.json", model)
    models, meta = cohorts(folder, list(LABELS), FIRST, END)
    manifest = dict(meta, lead=480, delay=5, timeout=90)
    initialize(trial, folder, manifest)
    return models, manifest


def market(t):
    i = (t - FIRST) // 3600
    px = 100.0 - i
    quotes = {s: [px, px - 0.01, px + 0.01] for s in SYMBOLS}
    books = {
        s: dict(
            bids=[[px - 0.01, 500.0]], asks=[[px + 0.01, 500.0]], received=t * 1000 - 3000, E=t * 1000 - 3100
        )
        for s in SYMBOLS
    }
    orders = {}
    if t < END:
        rules = dict(tick=0.01, step=0.01, minimum=0.01, notional=5.0)
        for s in SYMBOLS:
            bid, ask = books[s]["bids"], books[s]["asks"]
            orders[s] = dict(
                book=dict(bids=bid, asks=ask, E=t * 1000 + 5150),
                time=t * 1000 + 5240,
                symbol=s,
                rules=rules,
                boundary=t,
            )
    return dict(boundary=t, quotes=quotes, before=books, entries=orders)


def schedule(trial, desk, t, models, versions):
    root = trial / "events" / str(t)
    factors = {s: dict(turnover=0.0) for s in CANDIDATES}
    frozen(
        root / "inputs.json",
        dict(
            inputs={str(t): "test"},
            market_cutoff=t - 3600,
            breadth=0.1,
            week_up=False,
            trigger=False,
            factors=factors,
        ),
    )
    checksum_market = digest(root / "inputs.json")
    objectives = {}
    for n in models:
        weights = {s: 0.0 for s in SYMBOLS}
        weights["BTCUSDT"] = 0.25
        objectives[n] = dict(
            rate=True,
            due=t == FIRST,
            stride=6,
            reinvest=False,
            threshold=0.005,
            volume=dict.fromkeys(SYMBOLS, 1.0e8),
            weights=weights,
        )
    decision = dict(
        boundary=t,
        issued_ms=t * 1000 - 90000,
        input_end=t - 3600,
        due=[],
        targets=objectives,
        trial=digest(trial / "trial.json"),
        inputs=checksum_market,
    )
    frozen(root / "decision.json", decision)
    proof = digest(root / "decision.json")
    lock = trial / "locks" / f"{t}.json"
    frozen(
        lock, dict(trial=decision["trial"], stamp=t * 1000 - 82000, decision=proof, inputs=checksum_market)
    )
    frozen(
        trial / "witness" / f"{t}.json",
        dict(boundary=t, received=t * 1000 - 78000, decision=proof, lock=digest(lock), market="test"),
    )
    view = dict(
        symbols=SYMBOLS,
        asof=t - 3600,
        regime="下跌 · 高波动",
        slot=3,
        trend=-1.5,
        impulse=-1.6,
        close=[100.0] * 20,
        risk=[0.025] * 20,
        relative=[0.0] * 20,
        imbalance=[-0.1] * 20,
        volatility_ratio=1.5,
        flow=-0.08,
        breadth=0.1,
        factors=dict(breadth_6=-0.4),
        funding_by_symbol=[0.1] * 20,
        activity=[0.2] * 20,
        metrics=[[None] * 4 for s in SYMBOLS],
        external=0,
    )
    tick = dict(boundary=t, universes={"liquid": view})
    plans = {}
    for n, m in models.items():
        f = trial / n
        current = read(f / "paper.json") if t > FIRST else new_account(m, versions[n], FIRST)
        uid = "forward." + n
        plans[uid] = plan_for(uid, f, current, m, tick, {}, t * 1000 - 74000, True, 6)
    file = desk / f"plans/{t}.json"
    frozen(
        file,
        dict(mode="事前记录", source=proof, boundary=t, issued_ms=t * 1000 - 72000, market=view, plans=plans),
    )
    frozen(desk / f"received/{t}.json", dict(stamp=t * 1000 - 70000, source=proof, sha256=digest(file)))
    return decision


def prepare(root):
    trial = root / "forward"
    desk = root / "desk"
    cards = root / "cards"
    models, manifest = records(root / "models", trial)
    proposals = {}
    rates = {}
    for t in range(FIRST, END + 1, 3600):
        deal = payment = None
        if t < END:
            deal = schedule(trial, desk, t, models, manifest["versions"])
            proposals[t] = read(desk / f"plans/{t}.json")
            rates[str(t)] = []
            payment = dict(boundary=t, rows=[])
        commit(trial, manifest, models, deal, market(t), payment)
    rankings(trial, root / "forward-review")
    decisions = []
    effects = []
    history = []
    published = END * 1000 + 5000
    for n, m in models.items():
        uid = "forward." + n
        account = read(trial / n / "paper.json")
        entries = cycle(trial / n, None)
        for entry in entries:
            t = entry["start"]
            evidence = proposals[t]
            card = make_card(uid, trial / n, trial, root, account, m, entries, entry, evidence, END, rates)
            history.append(revision(separate(card), None, published))
            effects.extend([n, utc(t), k, v] for k, v in entry["parts"].items())
            decisions.append(
                [
                    n,
                    utc(t),
                    entry["net"],
                    entry["action"],
                    entry["worst"],
                    entry["worst_net"],
                    entry["direction_grade"],
                    verdict(entry),
                    evidence["plans"][uid]["rule"],
                    "",
                    0,
                ]
            )
    index = publish_cards(cards, history, END, published)
    folder = desk / "results" / str(END)
    folder.mkdir(parents=True)
    write(
        folder / "decisions.csv",
        "账户 时点UTC 净收益 账户动作 最差合约 最差合约损益 方向验证 原因假设 事前建议 修订 引用经验数".split(),
        decisions,
    )
    write(folder / "contributions.csv", "账户 时点UTC 分项 损益".split(), effects)
    frozen(
        folder / "issuance.json",
        dict(boundary=END, at=published, sources={str(t): checksum(v) for t, v in proposals.items()}),
    )
    frozen(
        folder / "index.json",
        dict(
            through=END,
            book=digest(trial / "status.json"),
            cards=index,
            cases=len(decisions),
            files={s: digest(folder / s) for s in ("decisions.csv", "contributions.csv", "issuance.json")},
        ),
    )
    return trial, desk, cards, root / "forward-diagnosis"


def test_forward_evidence_timing_components_options_and_downloads(tmp_path):
    trial, desk, cards, out = prepare(tmp_path)
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/forward-diagnosis").status_code == 204
        count, stamp = publish(trial, desk, cards, out)
        assert count == 108 and stamp == read(out / "latest.json")["sha256"]
        assert "diagnosisRows" in api.get("/").text
        assert "diagnosisRows" in api.get("/forward-diagnosis.js").text
        body = api.get("/api/forward-diagnosis").json()
        assert len(body["rows"]) == 108
        for row in body["rows"]:
            assert row["issued"] < row["start"] * 1000
            assert math.fsum(row[k] for k in EFFECTS) == pytest.approx(row["pnl"])
            assert ("6" in row["comparisons"]) == (row["start"] == FIRST)
            assert "1" in row["comparisons"]
        for name in ("effects.csv", "reviews.csv"):
            link = "/api/forward-diagnosis/" + name
            result = api.get(link, params={"through": END})
            assert "attachment" in result.headers["content-disposition"]
            items = list(csv.reader(io.StringIO(result.content.decode("utf-8-sig"))))
            assert len(items) == 109 and all(len(r) == len(items[0]) for r in items)
            assert api.get(link, params={"through": FIRST}).status_code == 409
        assert api.get("/api/forward-diagnosis/internal.json", params={"through": END}).status_code == 404
        (out / "snapshots" / str(END) / "reviews.csv").write_text("changed")
        assert api.get("/api/forward-diagnosis/reviews.csv", params={"through": END}).status_code == 503
        receipt = desk / f"received/{FIRST}.json"
        atomic_json(receipt, dict(read(receipt), stamp=FIRST * 1000))
        with pytest.raises(ValueError, match="事前判断时间无效"):
            publish(trial, desk, cards, out)
        (desk / f"results/{END}/contributions.csv").write_text("changed")
        with pytest.raises(ValueError, match="复盘附件"):
            publish(trial, desk, cards, out)
