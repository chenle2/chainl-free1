import hashlib
import pytest
from fastapi.testclient import TestClient
from microstructure.watch import atomic_json
from sim.live_table import write
from web.monitor import create_app
from web.fund_comparison import ARTIFACTS, LIMITS, STRATEGIES

FIRST = 1798358400


def prepare(root, hours):
    when = FIRST + hours * 3600
    folder = root / "funds/snapshots" / str(when)
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(
        first=FIRST, through=when, period=hours, paper=True, initial=10000, history=[], rows=[], files={}
    )
    for uid in STRATEGIES:
        for cap in LIMITS:
            if cap >= 2500:
                entry = dict(
                    id=uid,
                    limit=cap,
                    count=8,
                    trades=8,
                    direction=-cap * 0.05,
                    gross=cap * 0.95,
                    net=hours * 1.5 if hours else None,
                    rate=1.5 if hours else None,
                    draw=0.0 if hours else None,
                    expenses=0.35 if hours else None,
                )
                data["rows"].append(entry)
            for budget in sorted({10000, cap}):
                for tier in ("regular", "pressure"):
                    rate = cap / 10000 if tier == "regular" else cap / 12000
                    entry = dict(
                        id=uid,
                        initial=budget,
                        limit=cap,
                        tier=tier,
                        rate=rate,
                        worst=-0.01,
                        restarted=rate + 0.01,
                        annual=21.0,
                        draw=19.0,
                        day=-42.0,
                        month=-209.0,
                        below=180,
                        blocked=0.05,
                        gap=1.0,
                        early=rate if budget == 10000 else None,
                        early_risk=30.0 if budget == 10000 else None,
                    )
                    data["history"].append(entry)
    for file in ARTIFACTS:
        write(folder / file, ["账户", "持仓上限"], [[r["id"], r["limit"]] for r in data["rows"]])
        data["files"][file] = hashlib.sha256((folder / file).read_bytes()).hexdigest()
    save(root, data)
    return data


def save(root, data):
    when = data["through"]
    path = root / "funds/snapshots" / str(when) / "summary.json"
    atomic_json(path, data)
    atomic_json(
        root / "funds/latest.json", dict(through=when, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    )


def test_amount_display_and_bound_exports(tmp_path):
    with TestClient(create_app(tmp_path)) as app:
        assert app.get("/api/funds").status_code == 204
        assert app.get("/api/funds/history.csv", params={"through": FIRST}).status_code == 404
        assert "fundsRows" in app.get("/").text and "fundsTier" in app.get("/funds.js").text
        before = prepare(tmp_path, 0)
        assert app.get("/api/funds").json() == before
        data = prepare(tmp_path, 6)
        assert app.get("/api/funds").json() == data
        assert all(r["net"] is None for r in before["rows"])
        assert len(data["history"]) == 36 and len(data["rows"]) == 6
        for csv in ARTIFACTS:
            uri = "/api/funds/" + csv
            assert app.get(uri, params={"through": FIRST}).status_code == 409
            response = app.get(uri, params={"through": data["through"]})
            assert response.status_code == 200
            assert hashlib.sha256(response.content).hexdigest() == data["files"][csv]
            assert "attachment" in response.headers["Content-Disposition"]
        assert app.get("/api/funds/no-file.csv", params={"through": FIRST}).status_code == 404


@pytest.mark.parametrize(
    "issue", ["profile", "row", "clock", "fee", "equity", "double", "balance", "empty", "start"]
)
def test_invalid_budget_snapshots_never_appear_as_completed(tmp_path, issue):
    data = prepare(tmp_path, 0 if issue == "start" else 3)
    if issue == "profile":
        data["history"].pop()
    elif issue == "row":
        data["rows"].pop()
    elif issue == "clock":
        data["period"] = 2
    elif issue == "fee":
        data["rows"][0]["expenses"] = None
    elif issue == "equity":
        data["rows"][1]["net"] += 2.0
    elif issue == "double":
        data["rows"][1] = data["rows"][0]
    elif issue == "balance":
        data["history"][0]["initial"] = 9000
    elif issue == "empty":
        data["rows"][1]["count"] = -2
    elif issue == "start":
        data["rows"][0]["net"] = 0.0
    save(tmp_path, data)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/funds").status_code == 503


def test_market_report_attachments_check_hash(tmp_path):
    data = prepare(tmp_path, 1)
    folder = tmp_path / "funds/snapshots" / str(data["through"])
    with TestClient(create_app(tmp_path)) as client:
        (folder / "early.csv").write_bytes(b"old")
        assert client.get("/api/funds/early.csv", params={"through": data["through"]}).status_code == 503
        (folder / "summary.json").write_bytes(b"{}")
        assert client.get("/api/funds").status_code == 503
