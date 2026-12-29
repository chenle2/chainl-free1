from __future__ import annotations

import numpy as np
import pytest

from sim.entry_memory import ACTIONS
from sim.goal_review import details, shadow_breakdown, summarize_levels


def test_different_defaults_compare_only_identical_settled_days():
    group = np.zeros((2, 5, 15))
    group[:, :, 1] = 30
    group[:, :, 5] = np.array([[1, 3, 5, 200, -2], [2, 4, 6, -200, 0]])
    group[1, 3, 0] = 1
    group[1, 4, 0] = 2
    group[0, 2, 0] = 3
    group[0, 0, 10] = 2
    rows = summarize_levels(group, (1, 8))
    assert rows[0]["common"] == rows[1]["common"] == 2
    assert rows[0]["median"] == 2 and rows[1]["median"] == 3
    assert rows[0]["active"] == 1 and rows[1]["liquidations"] == 1 and rows[0]["open"] == 1
    group[0, 0, 1] = 29
    with pytest.raises(ValueError):
        summarize_levels(group, (1, 8))


def test_daily_net_uses_credited_cash_without_carrying_over_excess():
    result = []
    cash = 80
    for day in range(30):
        net = 25 if day % 2 == 0 else 9.99
        result.append(
            {
                "日初": day * 86400,
                "期初": cash,
                "期末": cash + net,
                "毛额": net + 1,
                "手续费": 1.1,
                "资金费": -0.1,
                "结算净额": net,
                "情形": "测试",
                "开仓": 1,
                "最大敞口": 80,
            }
        )
        cash += net
    remove = [
        {
            "移除标的": "TEST",
            "可影响": 1,
            "退出状态": "0",
            "移除后净额": 0,
            "保留贡献": cash - 80,
            "移除后达标天数": 0,
            "移除后最长": 0,
        }
    ]
    sample = details(result, remove, 0, 80, 10)
    assert sample["achieved"] == 15 and sample["longest"] == 1 and sample["net"] > 300
    assert sample["otherDays"] == 0
    result[12]["期初"] += 0.01
    with pytest.raises(ValueError):
        details(result, remove, 0, 80, 10)


def test_pending_shadow_results_and_duplicate_credit_are_rejected():
    paths = {k: {"filled": i == 3, "net": -0.12 if i == 3 else 0.0} for i, k in enumerate(ACTIONS)}
    case = {
        "paths": paths,
        "start": 100,
        "end": 200,
        "known": 201,
        "id": "demo",
        "shadowOnly": True,
        "accountCredit": 0,
        "complete": True,
    }
    with pytest.raises(ValueError):
        shadow_breakdown([case], 200)
    with pytest.raises(ValueError):
        shadow_breakdown([case, case], 202)
    report = shadow_breakdown([case, {**case, "id": "second", "complete": False}], 201)
    assert report["plans"] == 2 and report["complete"] == 1 and report["missed"] == 1
    assert report["alternatives"][3]["net"] == -0.12
    case["accountCredit"] = -0.12
    with pytest.raises(ValueError):
        shadow_breakdown([case], 202)
