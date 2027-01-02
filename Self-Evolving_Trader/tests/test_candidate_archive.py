from __future__ import annotations

from pathlib import Path

import pytest

from sim.candidate_archive import BASE, REGISTRY, STUDIES, digest, read, validate

PROJECT = Path(__file__).resolve().parents[1]


def stored():
    return read(PROJECT / REGISTRY)


def test_catalog_keeps_both_kinds_with_recoverable_parameters():
    catalog = stored()
    validate(catalog)
    for name in STUDIES:
        assert digest(PROJECT / BASE / (name + ".json")) == catalog["证据"][name]["计划"]
    nominees = catalog["收益候选"]
    assert len(nominees) == 57 and {r["编号"] for r in nominees if r["风险通过组数"] == 4} == {
        3006,
        3060,
        3114,
    }
    assert sum(r["重启复验"]["未结清"] for r in nominees) == 3
    (special,) = catalog["专项候选"]
    assert special["收益筛选"] == "未通过" and special["独立事件"] == 1
    assert special["相关路径"] == 46
    for item in nominees:
        assert item["参数"]["复投"] <= 0.25 and item["最长连续"] < 30
        assert sum(row["成交变化"] for row in item["跨年三日"]) == 0


@pytest.mark.parametrize(
    "k,value",
    [("实盘", True), ("允许采用", True), ("连续盈利达标", True), ("保留原因", " "), ("复验方向", "")],
)
def test_retention_has_no_power_to_activate(k, value):
    data = stored()
    data["收益候选"][0][k] = value
    with pytest.raises(ValueError):
        validate(data)


def test_wrong_profit_or_duplicate_version_is_rejected():
    data = stored()
    data["收益候选"][0]["四年压力"]["净差"] = -1.0
    with pytest.raises(ValueError):
        validate(data)
    data = stored()
    data["收益候选"].append(data["收益候选"][0])
    with pytest.raises(ValueError):
        validate(data)
