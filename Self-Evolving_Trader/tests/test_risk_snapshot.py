from datetime import datetime, timezone
from hashlib import sha256
import json

from fastapi.testclient import TestClient
import pytest

from sim.group_ledger import frozen
from sim.regime_observation import digest
from sim.risk_snapshot import AMOUNTS, LAGS, forward, histograms
from web.monitor import create_app


def ts(year, month):
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())


def calendar_rows():
    periods = [
        ("早期", 2022, 1, ts(2023, 1)),
        ("原名单", 2023, 1, 1798156800),
        ("末年替换", 2023, 1, 1798156800),
    ]
    periods.extend(("滚动", year, m, ts(year + 1, m)) for year in range(2023, 2026) for m in range(1, 13))
    for label, year, month, end in periods:
        start = ts(year, month)
        for cap in AMOUNTS:
            for lag in LAGS:
                yield dict(
                    样本=label,
                    开始年=year,
                    开始月=month,
                    上限=cap,
                    延迟=lag,
                    起始=start,
                    截止=end,
                    小时=(end - start) // 3600,
                    最高时点=start,
                    低点=start + 3600,
                    窗口小时=start,
                    每小时=0,
                    期末=10000,
                    回撤=1,
                    最差小时=-1,
                    最差日=-1,
                    最差月=-1,
                    缺少分钟=0,
                    恢复小时=2,
                    初始亏损=-1,
                )


def test_integrity_for_starting_periods(tmp_path):
    rows = list(calendar_rows())
    assert len(rows) == 546
    published = histograms(rows)
    assert len(published) == 14 and all(len(q["rolling"]) == 36 for q in published)
    with pytest.raises(ValueError):
        histograms(rows[:-1])
    with pytest.raises(ValueError):
        histograms(rows + [rows[0]])
    with pytest.raises(ValueError):
        histograms([*rows[:-1], dict(rows[-1], 期末=10001)])
    trial = tmp_path / "six-rotation"
    t = 1798405200
    mark = trial / "trial.json"
    frozen(mark, dict(paper=True, first=t, stop=t + 21600, issued=t * 1000 - 60000))
    outcome = forward(trial, t)
    assert outcome["accounts"] == [] and outcome["trial"] == digest(mark)
    with pytest.raises(ValueError):
        forward(trial, t - 3600)
    with pytest.raises(ValueError):
        forward(trial, t + 7 * 3600)
    with pytest.raises(FileNotFoundError):
        forward(trial, t + 3600)
    batch = trial / "outcomes" / str(t + 3600)
    frozen(batch / "report.json", dict(through=t + 3600, trial=outcome["trial"], links=[]))
    with pytest.raises(ValueError):
        forward(trial, t + 3600)


def test_risk_page_and_signed_snapshot(tmp_path):
    place = tmp_path / "pressure-review" / "risk-board"
    t = 1798405200
    doc = dict(
        through=t,
        history=dict(accounts=histograms(list(calendar_rows())), daily=dict(count=1)),
        incident=[
            dict(cap=c, delay=d, start=s, legs=[dict(gain=0.0) for _ in range(20)])
            for c in (1000, 2500, 5000, 10000)
            for d in LAGS
            for s in ("2023-01", "2025-07", "2025-10")
        ],
        protection=[
            dict(cap=c, delay=d, action=a, wait=w, path=[[k, 10000.0] for k in range(20)])
            for c in (2500, 10000)
            for d in LAGS
            for a in (0, 1, 2, 7, 10)
            for w in (1, 3, 10)
            if a or w == 1
        ],
        forward=dict(start=t, stop=t + 21600, hours=0, accounts=[]),
    )

    def write_file():
        text = json.dumps(doc)
        place.mkdir(exist_ok=True, parents=True)
        target = place / f"{t}.json"
        target.write_text(json.dumps(dict(data=text, checksum=sha256(text.encode()).hexdigest())))
        return target

    with TestClient(create_app(tmp_path)) as client:
        assert "/risk" in client.get("/").text
        assert "/risk" in client.get("/validation").text
        assert "/risk.js" in client.get("/risk").text
        assert "application/javascript" in client.get("/risk.js").headers["content-type"]
        assert "text/css" in client.get("/validation.css").headers["content-type"]
        assert client.get("/api/risk").status_code == 503
        target = write_file()
        ok = client.get("/api/risk")
        assert ok.json()["through"] == t and ok.json()["times"] == [t]
        assert client.get("/api/risk", params={"through": t - 3600}).status_code == 404
        data = client.get("/api/risk", params={"through": t, "download": "true"})
        assert "attachment" in data.headers["content-disposition"] and data.json() == doc
        target.write_text('{"data":"truncated","checksum":"wrong"}')
        assert client.get("/api/risk").status_code == 503
        doc["forward"]["hours"] = 1
        write_file()
        assert client.get("/api/risk").status_code == 503
        doc["forward"]["hours"] = 0
        doc["history"]["accounts"].pop()
        write_file()
        assert client.get("/api/risk").status_code == 503
