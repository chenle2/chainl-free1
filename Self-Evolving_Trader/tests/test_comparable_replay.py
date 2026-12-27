from itertools import product
import csv
import io
import pytest
from fastapi.testclient import TestClient

from sim.comparable_replay import COLUMNS, HOURS, LAGS, aggregate, grouped, expected_paths, checked
from sim.regime_observation import digest
from microstructure.watch import atomic_json
from web.monitor import create_app
from sim.position_evidence import selection


def test_pace_report_uses_actual_batch_count_and_verifies_contribution(tmp_path):
    fields = "年 排除LAB 延迟 标识 策略 周期 小时 组合数 每小时 最低 最高 盈利组合 盈利月 平均回撤 最差回撤 最差日 交易成本每小时 资金费每小时 平均敞口 每小时调仓额 暂缓批次 有效调仓 主要合约 首项净收益 扣首项每小时 去掉最佳三日每小时".split()
    record = dict(
        zip(
            fields,
            [
                2023,
                0,
                -1,
                "positions-12h",
                "持仓差异",
                12,
                8760,
                36,
                1.2,
                1.0,
                1.4,
                36,
                8,
                15.0,
                19.0,
                -700,
                0.3,
                -0.2,
                9300,
                120.0,
                60,
                26220,
                "BTCUSDT",
                1752,
                1.0,
                0.9,
            ],
            strict=True,
        )
    )
    row = selection(record)
    with pytest.raises(ValueError, match="覆盖"):
        selection(dict(record, 有效调仓=8760))
    with pytest.raises(ValueError, match="合约贡献"):
        selection(dict(record, 首项净收益=1753))
    with pytest.raises(ValueError, match="起点"):
        selection(dict(record, 组合数=18))
    sample = dict(
        year=2023,
        excluded=0,
        mode="常规",
        name="原配置",
        rate=0.31,
        change=0.0,
        count=18,
        better=0,
        dd=13.2,
        drift=0.0,
        day=-73.0,
        admitted=None,
    )
    atomic_json(
        tmp_path / "studies.json",
        dict(
            replay=dict(pace=dict(rows=[row], digest="a" * 64), limits=dict(rows=[sample], digest="b" * 64))
        ),
    )
    with TestClient(create_app(tmp_path)) as client:
        for slug, stamp in (("position-pace", "a"), ("weight-limits", "b")):
            answer = client.get(f"/api/{slug}.csv")
            assert answer.status_code == 200
            header, data = list(csv.reader(io.StringIO(answer.content.decode("utf-8-sig"))))
            assert len(header) == len(data) and data[-1] == stamp * 64
            assert f'href="/api/{slug}.csv"' in client.get("/").text


def test_matching_csv_endpoints_serve_the_selected_snapshot(tmp_path):
    rows = aggregate(grouped(prepared_file(tmp_path / "trials.csv")))
    arm = dict(rows[0], mode="600", lo=-0.125, hi=0.75, drift=0.01, months=4)
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/replay.csv").status_code == 404
        atomic_json(tmp_path / "studies.json", dict(replay=dict(digest="e" * 64, tables=rows, arms=[arm])))
        for target, n, index in (("replay", 400, 10), ("signal-effects", 1, 8)):
            req = client.get(f"/api/{target}.csv")
            assert req.status_code == 200 and req.content.startswith(b"\xef\xbb\xbf")
            assert f'attachment; filename="chainl-{target}.csv"' == req.headers["content-disposition"]
            assert req.headers["cache-control"] == "no-store"
            parsed = list(csv.reader(io.StringIO(req.content.decode("utf-8-sig"))))
            assert len(parsed) == n + 1 and all(
                len(x) == len(parsed[0]) and x[-1] == "e" * 64 for x in parsed[1:]
            )
            assert float(parsed[1][index]) == rows[0]["rate"]
            assert parsed[1][2:4] == ["2023-01-01", "2024-01-01"]
            assert f'href="/api/{target}.csv"' in client.get("/").text
        assert parsed[1][5] == "高费用 · 600 秒"


def prepared_file(path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLUMNS)
        for (yr, family, omit, cap, arm), phases in expected_paths():
            for phase, lag in product(range(phases), LAGS):
                hours = HOURS[yr]
                average = 1.0 + phase * 0.01 + lag * 0.001 + arm * (1.0 if lag == 0 else -0.25)
                out.writerow(
                    [
                        yr,
                        family,
                        omit,
                        cap,
                        arm,
                        phase,
                        lag,
                        hours,
                        average * hours,
                        12 + arm,
                        -140,
                        80,
                        21,
                        5100,
                        500000,
                        25,
                        300,
                        5,
                        4,
                        1,
                        "BTCUSDT",
                        500,
                        8,
                        -200,
                        2300,
                    ]
                )
    return path


def test_paired_lag_and_year_return_comparisons_in_monitor(tmp_path):
    f = prepared_file(tmp_path / "trials.csv")
    sets = grouped(f)
    assert sum(map(len, sets.values())) == 4320
    output = aggregate(sets)
    assert len(output) == 400
    atomic_json(tmp_path / "studies.json", dict(replay=dict(tables=output)))
    with TestClient(create_app(tmp_path)) as client:
        page = client.get("/").text
        report = client.get("/api/studies").json()["replay"]
    assert 'id="replay"' in page and 'id="componentBody"' in page and "showReplay();" in page
    choices = [
        x
        for x in report["tables"]
        if x["year"] == 2026
        and x["kind"] == "relative"
        and x["excluded"] == 1
        and x["capital"] == 0
        and x["arm"] == 1
    ]
    bylag = {x["lag"]: x for x in choices}
    cohort = bylag[-1]
    assert cohort["change"] == pytest.approx(1 / 6)
    assert (cohort["count"], cohort["better"], cohort["worse"]) == (18, 6, 12)
    assert bylag[0]["change"] == pytest.approx(1.0) and bylag[180]["change"] == pytest.approx(-0.25)
    assert cohort["hours"] == 8592 and cohort["expired"] == 18 and cohort["partial"] == 90
    assert all(x["capital"] == x["excluded"] == 0 for x in output if x["kind"] == "schedule")
    assert {x["year"] for x in output if x["excluded"]} == {2026}
    assert {x["count"] for x in output if x["kind"] == "schedule"} == {48, 144}


def test_duplicate_and_missing_paths_rejected(tmp_path):
    path = prepared_file(tmp_path / "trials.csv")
    original = digest(path)
    checked(path, original)
    data = grouped(path)
    data[2026, "adaptive", 0, 0, 2].pop((3, 180))
    with pytest.raises(ValueError, match="未配对"):
        aggregate(data)
    with path.open(encoding="utf-8-sig") as f:
        duplicate = f.readlines()[1]
    with path.open("a", encoding="utf-8") as f:
        f.write(duplicate)
    with pytest.raises(ValueError, match="重复"):
        grouped(path)
    with pytest.raises(ValueError, match="不符"):
        checked(path, original)


@pytest.mark.parametrize(
    ("index", "replacement"), [(7, "720"), (8, "nan"), (9, "101"), (17, "999"), (20, "invalid")]
)
def test_malformed_cash_flow_and_count_data_rejected(tmp_path, index, replacement):
    path = tmp_path / "bad.csv"
    row = [
        2026,
        "adaptive",
        0,
        0,
        0,
        0,
        0,
        8592,
        124.46,
        24,
        -200,
        80,
        21,
        5100,
        500000,
        25,
        300,
        5,
        4,
        1,
        "BTCUSDT",
        500,
        8,
        -200,
        2300,
    ]
    row[index] = replacement
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([COLUMNS, row])
    with pytest.raises(ValueError):
        grouped(path)
