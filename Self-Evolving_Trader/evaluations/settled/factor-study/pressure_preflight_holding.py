from pathlib import Path
import csv
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from fastapi.testclient import TestClient
from web.monitor import create_app
from web.loss_review import get_runs, sample, page, select_rows, holding_comparisons
from sim.group_ledger import read
from sim.regime_observation import digest

ROOT = Path("/home/cl/chainl-free/state/perp")
HOME = ROOT / "pressure-review"


def group(run):
    series = sample(run)
    trades, impact, labels, clock, fields = series
    loss = trades[:, 11] < -1.0e-9
    ids = np.flatnonzero(loss)
    result = page(series, ids, 0, 3)
    assert len(ids) == sum(result["causes"]) and len(ids) == result["count"]
    assert len(clock) in (8760, 8784, 8592)
    decisions = holding_comparisons(HOME, run)
    return (
        len(decisions),
        len(trades),
        len(ids),
        float(np.max(abs(trades[:, 11] - impact[:, :7].sum(1)), initial=0.0)),
    )


def verify(parallel):
    runs = get_runs(HOME)
    assert len(runs) == 5460
    with ProcessPoolExecutor(max_workers=parallel, mp_context=get_context("fork")) as pool:
        stats = np.asarray(list(pool.map(group, runs, chunksize=32)))
    assert stats[:, 0].sum() == 8032 * 3
    print("信号复盘", stats[:, 0].sum(), flush=True)
    stats = stats[:, 1:]
    assert stats[:, 0].sum() == 21256847 and stats[:, 1].sum() == 10935871
    print("全量验证", len(runs), stats[:, 0].sum(), stats[:, 1].sum(), stats[:, 2].max(), flush=True)
    with TestClient(create_app(ROOT)) as c:
        for path in ("/", "/losses", "/losses.js", "/api/watch", "/api/funds", "/api/forward-diagnosis"):
            response = c.get(path)
            assert response.status_code == 200 and len(response.content) > 200, path
        catalog = c.get("/api/losses").json()
        assert len(catalog["runs"]) == 5460
        data = read(HOME / "attribution-03/summary.json")
        assert digest(HOME / "attribution-03/index.csv") == data["files"]["index.csv"]
        checked = 0
        for i in [
            0,
            290,
            479,
            480,
            1752,
            2579,
            2580,
            3232,
            4312,
            4321,
            4739,
            4740,
            4744,
            4891,
            5135,
            5253,
            5457,
            5458,
            5459,
        ]:
            target = "/api/losses/" + str(i)
            rows = c.get(target).json()
            if i >= 4740:
                assert rows["comparisons"] == holding_comparisons(HOME, runs[i])
            assert rows["count"] > 0 and rows["records"] and rows["net"] < 0
            points, _ = select_rows(runs[i], 0, -1, "", 0, "all")
            assert rows["total"] == len(points[0])
            sample_row = rows["records"][0]
            assert abs(sum(sample_row["effect"]) - sample_row["net"]) < 1.0e-6
            traced = c.get(target, params=dict(symbol=sample_row["asset"], limit=1, side=sample_row["side"]))
            assert traced.json()["records"][0]["id"] == sample_row["id"]
            document = c.get(target, params=dict(download=True))
            assert (
                len(list(csv.reader(io.StringIO(document.content.decode("utf-8-sig"))))) == rows["count"] + 1
            )
            checked += rows["count"]
        print("导出核验记录", checked)


if __name__ == "__main__":
    verify(int(sys.argv[1]))
