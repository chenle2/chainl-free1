import hashlib

from fastapi.testclient import TestClient
import numpy as np
import pytest

from microstructure.watch import atomic_json
from sim.regime_grade import realized_returns
from sim.research_snapshot import check_ledger
from web.monitor import create_app


def test_research_export_and_consistent_release(tmp_path):
    folder = tmp_path / "research-review"
    name = "5" * 64
    stage = folder / name
    stage.mkdir(parents=True)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/research").status_code == 204
        assert client.get("/research.js").status_code == 200
        assert 'id="regimes"' in client.get("/").text
        contents = {
            "losses.csv": "时点,净收益\n7200,-1.2\n".encode("utf-8-sig"),
            "batch.test.json": b'{"code":1}',
        }
        for key, value in contents.items():
            (stage / key).write_bytes(value)
        mark = dict(identity=name, through=7200)
        atomic_json(
            stage / "index.json",
            dict(**mark, versions={k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}),
        )
        atomic_json(
            folder / "latest.json",
            dict(**mark, summary=hashlib.sha256((stage / "index.json").read_bytes()).hexdigest()),
        )
        reply = client.get("/api/research")
        assert reply.json()["through"] == 7200 and reply.headers["cache-control"] == "no-store"
        for key, value in contents.items():
            sample = client.get("/api/research/" + key, params={"identity": name})
            assert sample.content == value
            assert client.get("/api/research/" + key, params={"identity": "old"}).status_code == 409
        assert client.get("/api/research/index.json", params={"identity": name}).status_code == 404
        (stage / "losses.csv").write_text("incomplete")
        assert client.get("/api/research/losses.csv", params={"identity": name}).status_code == 503


def test_combined_intervals_are_graded_only_at_observed_endpoints():
    start = 3600
    end = start + 7200
    summary = dict(net=-1.5, hours=2, intervals=1)
    group = dict(
        through=end,
        summary=summary,
        rows=[dict(start=start, end=end, net=-1.5, parts=dict(direction=-1.0, fee=-0.5, spread=None))],
    )
    check_ledger(group, summary, end)
    assert realized_returns(group, start, start + 3600) is None
    assert realized_returns(group, start, end) == pytest.approx(-0.75)
    assert np.isclose(realized_returns(group, start, end) * 2, summary["net"])
    group["rows"][0]["parts"]["fee"] = 0.5
    with pytest.raises(ValueError):
        check_ledger(group, summary, end)
