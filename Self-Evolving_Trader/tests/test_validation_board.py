from hashlib import sha256
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sim.study_snapshot import fold_calendar, turnover
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from web.monitor import create_app


def test_cross_period_draw_and_hour():
    records = [
        (
            0,
            {
                "年": 2023,
                "区段": 0,
                "期初": 10000.0,
                "期末": 12000.0,
                "小时": 24,
                "平均持仓": 9000.0,
                "分钟回撤": 10.0,
                "最差小时": -3.0,
                "最差日": 20.0,
                "最高净值": 13000.0,
                "最低净值": 9500.0,
            },
        ),
        (
            1,
            {
                "年": 2024,
                "区段": 0,
                "期初": 12000.0,
                "期末": 10000.0,
                "小时": 24,
                "平均持仓": 11000.0,
                "分钟回撤": 17.0,
                "最差小时": -6.0,
                "最差日": -16.66,
                "最高净值": 12000.0,
                "最低净值": 10000.0,
            },
        ),
    ]
    edges = np.r_[np.full((1, 120), 12000.0), np.full((1, 120), 11000.0)]
    output = fold_calendar(records, edges, True)
    assert output["rate"] == 0.0 and output["hours"] == 48
    assert output["draw"] == pytest.approx(100 * (1.0 - 10000.0 / 13000.0))
    assert output["hour"] == pytest.approx(100 * (11000.0 / 12000.0 - 1.0))
    with pytest.raises(ValueError):
        fold_calendar(records, edges, False)


def test_registered_and_settled_turnover_groups(tmp_path):
    through = 1798401600
    group = tmp_path / "ratio-paper"
    area = group / "outcomes" / str(through)
    area.mkdir(parents=True)
    register = group / "trial.json"
    register.write_text(json.dumps(dict(paper=True, start=through - 3600, end=through + 3600)))
    profile = turnover(tmp_path, "调权", group.name, through - 3600, True)
    assert profile["records"] == []
    source = area / "summary.csv"
    values = [
        [
            model,
            delay,
            capital,
            factor,
            1,
            2.0,
            2.0,
            factor,
            factor,
            1.0,
            3.0,
            1,
            1,
            "BTCUSDT",
            factor,
            "",
            0.0,
        ]
        for model in (36, 56)
        for delay in (180, 600)
        for capital in (0, 1)
        for factor in (0.0, 0.25, 0.75)
    ]
    write_csv(
        source,
        "方案 延迟 复投 强度 经过小时 平均净收益 每小时 相对累计 每小时增量 较差起点 较好起点 成交变化 持仓差异 最大改善合约 最大改善 最大损失合约 最大损失".split(),
        values,
    )
    mark = area / "report.json"
    mark.write_text(
        json.dumps(dict(through=through, trial=digest(register), tables={source.name: digest(source)}))
    )
    result = turnover(tmp_path, "调权", group.name, through, True)
    assert len(result["records"]) == 24 and result["records"][-1]["difference"] == 0.75
    source.write_text("损坏")
    with pytest.raises(ValueError):
        turnover(tmp_path, "调权", group.name, through, True)


def test_snapshot_service_keeps_cutoff_and_does_not_serve_changed_records(tmp_path):
    start = 1798398000
    folder = tmp_path / "pressure-review" / "strategy-board"
    folder.mkdir(parents=True)
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/validation").status_code == 503
        assert "/validation" in api.get("/").text
        assert "/validation.js" in api.get("/validation").text
        assert "application/javascript" in api.get("/validation.js").headers["content-type"]
        for end in (start, start + 3600):
            groups = [
                dict(start=start, through=end, finish=start + 7200, records=[{"rate": 1}]) for _ in range(4)
            ]
            info = dict(
                through=end,
                simulations=groups,
                histories=[dict(rate=2.0)],
                ledger=[dict(gap=0.2)],
                checks=dict(valid=0),
            )
            value = json.dumps(info)
            path = folder / f"{end}.json"
            path.write_text(json.dumps(dict(data=value, checksum=sha256(value.encode()).hexdigest())))
        latest = api.get("/api/validation")
        assert latest.json()["through"] == start + 3600 and len(latest.json()["times"]) == 2
        old = api.get("/api/validation", params={"through": start, "download": "true"})
        assert "attachment" in old.headers["Content-Disposition"] and old.json()["through"] == start
        assert api.get("/api/validation", params={"through": start - 3600}).status_code == 404
        path.write_text('{"data":"test","checksum":"changed"}')
        assert api.get("/api/validation").status_code == 503
        assert api.get("/api/validation", params={"through": start}).status_code == 200
