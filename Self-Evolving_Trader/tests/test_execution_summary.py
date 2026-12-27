from __future__ import annotations

import csv
import json

import pytest

from sim.execution_summary import DELAYS, RETAIN, save, summarize


def records(folder):
    tables = {}
    main = "adaptive-6h-direction-first-selloff-momentum"
    groups = {
        "gap": [6, 12, 24],
        "keep": list(RETAIN),
        "entry": [prefix + main for prefix in ("", "confirm-", "relative-", "confirm-relative-")],
    }
    for kind, names in groups.items():
        file = folder / (kind + ".csv")
        tables[kind] = file
        with file.open("w", encoding="utf-8-sig", newline="") as output:
            table = csv.writer(output)
            table.writerow(list(range(20 if kind == "entry" else 16)))
            for model in names:
                for start in range(6):
                    for delay in DELAYS:
                        rate = start - 0.5 - delay / 100.0
                        if kind == "entry":
                            for budget in ("固定", "复投"):
                                table.writerow(
                                    [
                                        model,
                                        budget,
                                        start,
                                        delay,
                                        300,
                                        2040,
                                        1.5,
                                        rate,
                                        10.0,
                                        rate * 2040,
                                        200.0,
                                        -25.0,
                                        104,
                                        0,
                                        0,
                                        45,
                                        0.5,
                                        8000.0,
                                        120,
                                        15,
                                    ]
                                )
                        else:
                            table.writerow(
                                [
                                    "2026-10-01T00:00:00Z",
                                    model,
                                    start,
                                    delay,
                                    300,
                                    2040,
                                    3060.0,
                                    rate * 2040,
                                    104,
                                    0,
                                    200.0,
                                    -25.0,
                                    11000000.0,
                                    10.0,
                                    1.5,
                                    rate,
                                ]
                            )
    return tables


def test_summary_reports_only_verified_full_matrix(tmp_path):
    sources = records(tmp_path)
    report = summarize(sources)
    assert report["cases"] == 324 and report["fills"] == 324 * 104
    assert len(report["rows"]) == 18
    for row in report["rows"]:
        assert row["rate"] == pytest.approx(2.0)
        assert row["minute"] == pytest.approx(1.4)
        assert row["three"] == pytest.approx(0.2)
        assert row["positive"] == 5 and row["missing"] == 0
    save(report, tmp_path)
    assert json.loads((tmp_path / "execution-reviewed.json").read_text()) == report
    with (tmp_path / "execution-reviewed.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
        assert len(table) == 19 and all(len(row) == 15 for row in table)


def test_estimated_orders_block_verified_publication(tmp_path):
    sources = records(tmp_path)
    path = sources["entry"]
    with path.open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    table[1][13] = 1
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(table)
    partial = summarize(sources)
    assert partial["missing"] == 1
    with pytest.raises(ValueError, match="未匹配"):
        save(partial, tmp_path)
    assert not (tmp_path / "execution-reviewed.json").exists()


def test_extra_positioning_comparison_has_independent_results(tmp_path):
    files = records(tmp_path)
    tables = dict(files, crowd=files["keep"])
    report = summarize(tables)
    assert report["cases"] == 450 and report["missing"] == 0
    assert len([item for item in report["rows"] if item["family"].startswith("全体账户逆向")]) == 7


def test_replay_identity_and_full_offset_set_are_enforced(tmp_path):
    paths = records(tmp_path)
    domain = paths["gap"]
    with domain.open(encoding="utf-8-sig") as f:
        data = list(csv.reader(f))
    data[1][10] = "201"
    with domain.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(data)
    with pytest.raises(ValueError, match="同一对照"):
        summarize(paths)
    with domain.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(data[:-1])
    with pytest.raises(ValueError, match="不完整"):
        summarize(paths)
