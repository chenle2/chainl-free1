import csv
import hashlib

from fastapi.testclient import TestClient
import pytest

from microstructure.watch import atomic_json
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.position_reports import control_results, position_report
from sim.study_reports import compile_report
from web.monitor import create_app


def reports(folder):
    first = dict(start=0, label="第一批", rows=[dict(name="momentum", pnl=[-1.0, 3.0, 1.0])])
    second = dict(start=3600, label="第二批", rows=[dict(name="momentum", pnl=[1.0, 3.0])])
    atomic_json(folder / "intervals.json", dict(stop=10800, batches=[first, second]))
    for name, common in (("all-clock", True), ("all-by-start", False)):
        data = []
        for batch in (first, second):
            start = 3600 if common else batch["start"]
            hours = (10800 - start) // 3600
            total = sum(batch["rows"][0]["pnl"][-hours:])
            data.append(
                [
                    batch["label"],
                    "动量",
                    "momentum",
                    utc(start),
                    utc(10800),
                    hours,
                    total / hours,
                    total,
                    0.01 if start == 0 else 0.0,
                    1,
                    0.5,
                    0.0,
                    0.02,
                    0,
                    0.1,
                ]
            )
        write_csv(folder / (name + ".csv"), list(range(15)), data)
    table = [
        [
            "动量",
            "2025",
            "固定",
            key,
            365,
            0.1,
            0.14,
            0.1,
            0.1,
            -0.04,
            0.28,
            101,
            144,
            0.02,
            0.01,
            1.1,
            1.5,
            -0.03,
            0.24,
        ]
        for key in ("主动买卖失衡", "未平仓量", "合约相对指数溢价", "账户多空比")
    ]
    write_csv(folder / "marginals.csv", list(range(19)), table)


def test_compiled_studies_in_monitor(tmp_path):
    reports(tmp_path)
    report = compile_report(tmp_path, [("常规选币", tmp_path)])
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/studies").status_code == 204
        atomic_json(tmp_path / "studies.json", report)
        res = client.get("/api/studies")
        assert res.status_code == 200 and res.headers["Cache-Control"] == "no-store"
        assert res.json() == report
        assert [row["hours"] for row in report["common"]] == [2, 2]
        assert [row["rate"] for row in report["common"]] == [2.0, 2.0]
        assert [row["rate"] for row in report["by_batch"]] == [1.0, 2.0]
        assert sum(row["contribution"] for row in report["factors"]) == pytest.approx(0.4)
        assert "交易因素分析" in client.get("/").text


@pytest.mark.parametrize("hours", [0, 2])
def test_entry_window_has_separate_clock_and_net_difference(tmp_path, hours):
    reports(tmp_path)
    trial = tmp_path / "confirmation"
    trial.mkdir()
    values = []
    accounts = []
    for key, rate in (("primary", 1.0), ("confirm-primary", 1.25)):
        net = rate * hours
        accounts.append(dict(group=key, rate=rate if hours else None, net=net))
        values.append(
            [
                key,
                "动量",
                "原规则" if key == "primary" else "入选复核",
                utc(10800 - hours * 3600),
                utc(10800),
                hours,
                net,
                rate if hours else None,
                rate - 1.0 if hours else None,
                0.0,
                2,
                utc(10800),
                0.2,
                -0.1,
                0.01,
                0.02,
            ]
        )
    payload = dict(first=10800 - hours * 3600, through=10800, hours=hours, rows=accounts, finished=False)
    atomic_json(trial / "status.json", payload)
    write_csv(trial / "compare.csv", list(range(16)), values)
    summary = compile_report(tmp_path, [])
    assert summary["entry"]["hours"] == hours
    assert summary["entry"]["rows"][1]["delta"] == (0.25 if hours else None)
    assert len(summary["common"]) == 2
    values[0][6] += 1.0
    write_csv(trial / "compare.csv", list(range(16)), values)
    with pytest.raises(ValueError, match="累计收益"):
        compile_report(tmp_path, [])


@pytest.mark.parametrize(
    ("file", "column", "value", "error"),
    [
        ("all-clock.csv", 7, 105, "累计净收益"),
        ("all-clock.csv", 4, utc(14400), "结算时刻不同"),
        ("all-clock.csv", 3, utc(0), "共同时间"),
        ("all-clock.csv", 10, "nan", "非有限"),
        ("marginals.csv", 8, 0.04, "分项贡献"),
        ("marginals.csv", 11, 145, "正增益起点数"),
        ("marginals.csv", 17, 0.25, "区间顺序"),
    ],
)
def test_inconsistent_study_rejected_before_publication(tmp_path, file, column, value, error):
    reports(tmp_path)
    path = tmp_path / file
    with path.open(encoding="utf-8-sig") as stream:
        headers, *rows = list(csv.reader(stream))
    rows[0][column] = value
    write_csv(path, headers, rows)
    with pytest.raises(ValueError, match=error):
        compile_report(tmp_path, [("下跌阶段选币", tmp_path)])


def test_position_factors_and_interval_report_use_published_snapshot(tmp_path):
    watch = tmp_path / "observations" / "10800"
    watch.mkdir(parents=True)
    path = watch / "factors.csv"
    rows = [
        [utc(10800), utc(7200), f"X{i}USDT", 99, 100, 5, 10, -100, i, 1 + i / 100, 1.0, -1.0]
        for i in range(20)
    ]
    write_csv(path, list(range(12)), rows)
    receipt = dict(
        time=10800, issued_ms=10790000, sha256={"factors.csv": hashlib.sha256(path.read_bytes()).hexdigest()}
    )
    atomic_json(watch / "issued.json", receipt)
    results = [
        ["大户持仓比相对全体账户比", 1, n, "2026", 12, 8592, 1.1, 1.0, 0.9, 1, 0, 6, 8, 1, 2, 3, 17]
        for n in (6, 12, 24)
    ]
    write_csv(tmp_path / "direct-summary.csv", list(range(17)), results)
    live = tmp_path / "disparity"
    live.mkdir()
    accounts = []
    summary = []
    for step in (6, 12, 24):
        group = f"positions-{step}h"
        accounts.append(dict(group=group, net=0.5))
        summary.append([group, step, utc(10800), utc(18000), 2, 0.5, 0.25, 1.0, 8, 5.0, 0.0, 3.7])
    atomic_json(
        live / "status.json", dict(first=10800, through=18000, hours=2, rows=accounts, finished=False)
    )
    write_csv(live / "compare.csv", list(range(12)), summary)
    record = position_report(tmp_path, tmp_path)
    data = record["signal"]["quotes"]
    assert sum(item["selected"] == "多头" for item in data) == 4
    assert sum(item["selected"] == "空头" for item in data) == 4
    assert data[0]["symbol"] == "X19USDT" and data[-1]["symbol"] == "X0USDT"
    assert record["live"]["rows"][0]["rate"] == pytest.approx(0.25)
    assert record["history"][0]["positive"] == 8
    rows[0][7] = 0.1
    write_csv(path, list(range(12)), rows)
    with pytest.raises(ValueError, match="记录时间"):
        position_report(tmp_path, tmp_path)
    receipt["sha256"]["factors.csv"] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(watch / "issued.json", receipt)
    with pytest.raises(ValueError, match="合约溢价"):
        position_report(tmp_path, tmp_path)


def test_matched_accounts_start_after_both_groups_have_observed_endpoints(tmp_path):
    reports(tmp_path)
    first = 7200
    end = 10800
    data = []
    for batch in ("第一批", "第二批"):
        net = 1.0 if batch == "第一批" else 3.0
        data.append([batch, "动量", "momentum", utc(first), utc(end), 1, net, net, 0, 1, 0.1, -0.01, 0, 0, 0])
    for directory, batch in (("confirmation", "入选复核"), ("disparity", "持仓差异")):
        folder = tmp_path / directory
        model = folder / "case"
        model.mkdir(parents=True)
        atomic_json(folder / "trial.json", dict(start=3600, versions={"case": "version"}))
        events = [
            dict(start=3600, end=first, invalid=False, pnl={"X": 15.0}),
            dict(start=first, end=end, invalid=False, pnl={"X": -0.75}),
        ]
        atomic_json(model / "paper.json", dict(first=3600, model="version", hours=events))
        data.append(
            [batch, "对照", "case", utc(first), utc(end), 1, -0.75, -0.75, 0.0075, 1, 0.1, 0.01, 0, 0, 0]
        )
    write_csv(tmp_path / "all-78.csv", list(range(15)), data)
    result = compile_report(tmp_path, [])
    assert len(result["joint"]) == 4 and len(result["common"]) == 2
    assert {row["hours"] for row in result["joint"]} == {1}
    assert [v["net"] for v in result["joint"]] == [1.0, 3.0, -0.75, -0.75]
    final = tmp_path / "participation"
    (final / "next").mkdir(parents=True)
    atomic_json(final / "trial.json", dict(start=7200, versions={"next": "dataset"}))
    atomic_json(
        final / "next/paper.json",
        dict(first=7200, model="dataset", hours=[dict(start=7200, end=10800, invalid=False, pnl={"A": 0.1})]),
    )
    newest = ["账户比例对照", "新候选", "next", utc(first), utc(end), 1, 0.1, 0.1, 0, 1, 0.1, 0, 0, 0, 0]
    write_csv(tmp_path / "all-82.csv", list(range(15)), [*data, newest])
    complete = compile_report(tmp_path, [])
    assert len(complete["extended"]) == 5 and len(complete["joint"]) == 4
    data[-1][6] = data[-1][7] = 14.25
    write_csv(tmp_path / "all-78.csv", list(range(15)), data)
    with pytest.raises(ValueError, match="增补批次的净收益"):
        compile_report(tmp_path, [])


def test_paired_account_costs_keep_each_signal_as_its_own_control(tmp_path):
    records = []
    summary = []
    for key, net in (("relative-ratio", -4.0), ("global-accounts", 2.0)):
        for suffix, gain in (("", 0.0), ("-buffer", 1.5)):
            label = key + suffix
            records.append(dict(group=label, net=net + gain, rate=(net + gain) / 3))
            summary.append(
                [
                    label,
                    key,
                    0.25 if suffix else 0.0,
                    utc(3600),
                    utc(14400),
                    3,
                    net + gain,
                    (net + gain) / 3,
                    gain / 3,
                    1.5,
                    3,
                    0.3,
                    0.2,
                    0.1,
                    0.4,
                ]
            )
    atomic_json(tmp_path / "trial.json", dict(versions={item["group"]: "revision" for item in records}))
    atomic_json(
        tmp_path / "status.json", dict(first=3600, through=14400, hours=3, rows=records, finished=False)
    )
    write_csv(tmp_path / "compare.csv", list(range(15)), summary)
    data = control_results(tmp_path)
    assert [r["delta"] for r in data["rows"]] == pytest.approx([0, 0.5, 0, 0.5])
    summary[-1][8] = 1.0
    write_csv(tmp_path / "compare.csv", list(range(15)), summary)
    with pytest.raises(ValueError, match="净增益"):
        control_results(tmp_path)
