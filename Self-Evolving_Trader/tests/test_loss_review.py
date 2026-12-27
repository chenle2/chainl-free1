import csv
import io
import json

from fastapi.testclient import TestClient
import numpy as np
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from web.loss_review import CAUSES
from web.monitor import create_app


def history(root):
    base = root / "pressure-review"
    facts = base / "attribution-03"
    prices = base / "losses-01"
    facts.mkdir(parents=True)
    prices.mkdir(parents=True)
    clock = np.arange(1680001200, 1680001200 + 3600 * 5, 3600)
    names = np.array([["AAAUSDT", "BBBUSDT"]])
    state = np.zeros((5, 2, 16))
    state[0, 0, 6] = np.log(1.5)
    state[0, 0, 9] = np.nan
    state[1, 0, 6] = np.log(0.85)
    quotes = facts / "context-2023-0.npz"
    np.savez(quotes, clock=clock, symbols=names, state=state)
    fills = prices / "closed.npz"
    transactions = np.array(
        [
            [clock[0], clock[2], 0, 1, 1, 100, 90, -10, 0.2, 0.1, 0.1, -10.4, 0, 1],
            [clock[1], clock[3], 1, -1, 1, 70, 68, 2, 0.1, 0.1, 0, 1.8, 0, 1],
            [clock[2], clock[4], 0, 1, 1, 80, 80, 0, 0.2, 0.1, 0, -0.3, 1, 1],
        ],
        dtype=float,
    )
    np.savez(fills, exits=transactions, symbols=names)
    meta = facts / "credits.npz"
    matrix = np.array(
        [
            [-4, -6, 0, -0.1, -0.2, -0.1, 0, 1, 0, 1, 2, 0, 0.05, -0.1, 1, 2, 100],
            [1, 1, 0, -0.1, -0.1, 0, 0, -1, 1, 1, 3, 0, 0.03, 0, 1, 1, 70],
            [0, 0, 0, -0.1, -0.2, 0, 0, 4, 2, 2, 4, 0, 0, 0, 1, 1, 80],
        ],
        dtype=float,
    )
    np.savez(meta, attribution=matrix)
    registry = facts / "index.csv"
    write_csv(
        registry,
        "类型 年 递补 起点 延迟 复投 方案 原路径 原摘要 分解路径 分解摘要".split(),
        [[1, 2023, 0, 0, 180, 0, 2, fills.name, digest(fills), meta.name, digest(meta)]],
    )
    (facts / "summary.json").write_text(
        json.dumps(
            dict(
                components=CAUSES,
                ledgers=1,
                files={registry.name: digest(registry), quotes.name: digest(quotes)},
            )
        )
    )
    return meta


def test_loss_filters_details_and_download(tmp_path):
    history(tmp_path)
    with TestClient(create_app(tmp_path)) as api:
        assert "/losses" in api.get("/").text
        assert "/losses.js" in api.get("/losses").text
        assert "application/javascript" in api.get("/losses.js").headers["content-type"]
        assert api.get("/api/losses").json()["runs"] == [[0, "1/2", 2023, 0, 0, 180, 0]]
        path = "/api/losses/0"
        data = api.get(path, params={"limit": 1}).json()
        assert data["count"] == 2 and data["total"] == 3 and data["net"] == -10.7 and data["costFlips"] == 1
        entry = data["records"][0]
        assert entry["asset"] == "AAAUSDT" and entry["state"][9] is None
        assert entry["state"][6] == 1.5 and entry["latest"][6] == 0.85
        assert api.get(path, params={"offset": 1}).json()["records"][0]["cause"] == 4
        assert api.get(path, params={"cause": 4, "side": 1}).json()["count"] == 1
        assert api.get(path, params={"outcome": "profits", "symbol": "BBBUSDT"}).json()["net"] == 1.8
        assert api.get(path, params={"month": 2}).json()["count"] == 0
        exported = api.get(path, params={"download": True, "outcome": "all"})
        rows = list(csv.reader(io.StringIO(exported.content.decode("utf-8-sig"))))
        assert len(rows) == 4 and rows[1][0] == "AAAUSDT" and rows[1][10] == "合约相对走势"
        assert all(len(v) == len(rows[0]) for v in rows)


def test_loss_review_rejects_corrupt_results_and_invalid_ids(tmp_path):
    file = history(tmp_path)
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/losses/-1").status_code == 404
        assert api.get("/api/losses/1").status_code == 404
        assert api.get("/api/losses/0?limit=0").status_code == 400
        assert api.get("/api/losses/0?side=3").status_code == 400
        file.write_bytes(b"bad")
        assert api.get("/api/losses/0").status_code == 503


def test_combined_catalog_preserves_old_entries_and_checks_new_ledger(tmp_path):
    report = history(tmp_path)
    area = tmp_path / "pressure-review"
    version = area / "updated-05"
    version.mkdir()
    current = version / "one.npz"
    with np.load(area / "losses-01/closed.npz") as old, np.load(report) as source:
        np.savez(current, exits=old["exits"], symbols=old["symbols"], attribution=source["attribution"])
    index = version / "index.csv"
    write_csv(
        index,
        "类型 年 递补 起点 延迟 复投 方案 路径 摘要".split(),
        [[4, 2023, 0, 0, 180, 0, 41, current.name, digest(current)]],
    )
    context = digest(area / "attribution-03/summary.json")
    profile = dict(
        labels=CAUSES,
        context=context,
        methods={"41": "持仓与双市场主动量差"},
        ledgers=1,
        files={index.name: digest(index)},
    )
    status = version / "overview.json"
    status.write_text(json.dumps(profile))
    with TestClient(create_app(tmp_path)) as api:
        catalog = api.get("/api/losses").json()
        assert [r[1] for r in catalog["runs"]] == ["1/2", "4/41"]
        assert api.get("/api/losses/0").json() == api.get("/api/losses/1").json()
        status.write_text(json.dumps(dict(profile, context="changed")))
        assert api.get("/api/losses").status_code == 503


def test_exit_comparisons_include_unprofitable_skips_and_detect_inconsistent_pnl(tmp_path):
    prior = history(tmp_path)
    base = tmp_path / "pressure-review"
    folder = base / "causes-41"
    trials = folder / "comparisons"
    trials.mkdir(parents=True)
    ledger = folder / "sample.npz"
    with np.load(base / "losses-01/closed.npz") as market, np.load(prior) as attribution:
        np.savez(
            ledger, exits=market["exits"], symbols=market["symbols"], attribution=attribution["attribution"]
        )
    index = folder / "index.csv"
    write_csv(
        index,
        "类型 年 递补 起点 延迟 复投 方案 路径 摘要".split(),
        [[6, 2023, 0, 0, 180, 0, 4, ledger.name, digest(ledger)]],
    )
    moment = dict(
        horizon="方向结束",
        hours=12,
        keep=4.0,
        reduce=1.0,
        control=2.5,
        delta=-3.0,
        equal=-1.5,
        exposure=0.0,
        price=-3.15,
        execution=-0.15,
        funding=0.1,
        reserve=0.2,
    )
    event = dict(
        time=1680001200,
        asset="AAAUSDT",
        side=1,
        score=-1.1,
        growth=0.11,
        before=0.0,
        after=100.0,
        priorQty=1.0,
        remainingQty=0.0,
        oldQty=1.0,
        controlQty=0.5,
        history=[moment],
    )
    settings = [2023, 0, 0, 180, 0, 1]
    path = trials / "2023-0-0-180-0-1.json"

    def save():
        path.write_text(json.dumps(dict(settings=settings, events=[event])))
        info = dict(
            labels=CAUSES,
            context=digest(base / "attribution-03/summary.json"),
            methods={"4": "持仓冲突且增仓时退出"},
            ledgers=1,
            files={index.name: digest(index), "comparisons/" + path.name: digest(path)},
        )
        (folder / "overview.json").write_text(json.dumps(info))

    save()
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/losses").json()["runs"][1] == [1, "6/4", 2023, 0, 0, 180, 0]
        assert "comparisons" not in api.get("/api/losses/0").json()
        assert api.get("/api/losses/1").json()["comparisons"] == [event]
        assert "eventSelect" in api.get("/losses").text
        path.write_text("{}")
        assert api.get("/api/losses/1").status_code == 503
        moment["execution"] = 0.0
        save()
        assert api.get("/api/losses/1").status_code == 503
        moment["execution"] = -0.15
        settings[-1] = 0
        save()
        assert api.get("/api/losses/1").status_code == 503
