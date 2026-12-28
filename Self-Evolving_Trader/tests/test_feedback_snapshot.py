from __future__ import annotations

import json
from hashlib import sha256
from fastapi.testclient import TestClient
from sim.feedback_snapshot import categories
from sim.group_ledger import frozen
from web.monitor import create_app


def test_verified_demo_ledger_isolated_and_read_only(tmp_path):
    app = create_app(tmp_path)
    t = 1798436836356
    rows = [
        {
            "来源": "账户",
            "账户": "A",
            "开始": 1798434000,
            "结果": "亏损",
            "净收益": -0.02,
            "有效": 1,
            "证据": "价格与执行尚待分解",
            "成交数": 0,
        }
    ]
    c = categories(rows)
    assert c["loss"] == 1 and c["factors"][0]["cases"] == 1
    payload = dict(
        paper=True,
        through=1798436700,
        asof=t,
        coverage=c,
        venue=dict(
            start=t - 3600000,
            through=t,
            hours=1.0,
            initial=80.0,
            nav=79.98,
            net=-0.02,
            settled=-0.02,
            priceContribution=-0.01,
            funding=0.0,
            fee=0.01,
            valid=True,
            unrealizedRate=0.0,
            perHour=-0.02,
            perHourParts={"流程": -0.02, "信号": 0.0},
            contributions={"流程": -0.02, "信号": 0.0},
            orders=[],
        ),
        costed=[dict(rate=0.0001)],
    )
    folder = tmp_path / "pressure-review" / "feedback-board"
    file = folder / f"{t}.json"
    with TestClient(app) as client:
        path = "/api/pilot/feedback"
        assert client.get(path).status_code == 503
        value = json.dumps(payload)
        frozen(file, dict(data=value, checksum=sha256(value.encode()).hexdigest()))
        accepted = client.get(path)
        assert accepted.status_code == 200 and accepted.json() == payload
        assert "attachment" in client.get(path + "?download=true").headers["content-disposition"]
        assert client.post(path).status_code == 405
        assert "策略复盘" in client.get("/pilot").text
        payload["venue"]["settled"] = 0.0
        value = json.dumps(payload)
        file.write_text(json.dumps(dict(data=value, checksum=sha256(value.encode()).hexdigest())))
        assert client.get(path).status_code == 503
        file.write_text('{"data":"changed","checksum":"bad"}')
        assert client.get(path).status_code == 503
