from __future__ import annotations

import pytest

from sim import iteration_board
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.study_snapshot import table


def test_ledger_table_reconciles_and_rejects_duplicate_months(tmp_path):
    name = "accounts.csv"
    file = tmp_path / name
    fields = [
        "规模",
        "入场",
        "高费",
        "退出",
        "名单",
        "开始年",
        "开始月",
        "月数",
        "小时",
        "原净收益",
        "新净收益",
        "原每小时",
        "新每小时",
        "增量",
        "每小时增量",
        "原回撤",
        "新回撤",
        "新日损",
    ]
    rows = []
    for i in range(36):
        rows.append(
            [
                1,
                15,
                0,
                1,
                0,
                2023 + i // 12,
                1 + i % 12,
                12,
                8760,
                1,
                2,
                1 / 8760,
                2 / 8760,
                1,
                1 / 8760,
                4,
                3,
                0.9,
            ]
        )
    for tick in (15, 16, 17, 18):
        for fee in (0, 1):
            for replacement in (0, 1):
                rows.append(
                    [
                        1,
                        tick,
                        fee,
                        1 + fee * 2,
                        replacement,
                        2023,
                        1,
                        48,
                        34896,
                        4,
                        8,
                        4 / 34896,
                        8 / 34896,
                        4,
                        4 / 34896,
                        7,
                        6,
                        1.1,
                    ]
                )
    write_csv(file, fields, rows)
    stored = table(tmp_path, name, {name: digest(file)})
    decisions = [{"规模": 1, "入场": 15, "高费": 0, "改善起点": 36, "中位数": 1}]
    result = iteration_board.compare_windows(stored, decisions, [1])
    assert result[0]["stressWins"] == 16 and result[0]["minimum"] == 4
    stored[1]["开始月"] = stored[0]["开始月"]
    with pytest.raises(ValueError, match="时点重复"):
        iteration_board.compare_windows(stored, decisions, [1])


def test_current_evaluation_is_hidden_until_all_receipts_have_arrived(tmp_path):
    folder = tmp_path / "1" / "grade-60"
    source = folder.parent / "books-60.json"
    frozen(source, {"saved": 3600010})
    frozen(folder / "receipts" / "test.json", {"received": 3600050})
    group = {
        "valid": True,
        "net": 1.0,
        "perHour": 1.0,
        "fee": 0.1,
        "gross": 1.1,
        "funding": 0.0,
        "changed": False,
        "increment": 0,
    }
    frozen(
        folder / "result.json",
        {
            "paper": True,
            "minutes": 60,
            "start": 0,
            "finish": 3600000,
            "hours": 1.0,
            "sources": {"books-60.json": digest(source)},
            "accounts": {k: group for k in ("a", "b", "c", "d")},
        },
    )
    assert not iteration_board.trials(tmp_path, 3600049)
    visible = iteration_board.trials(tmp_path, 3600050)
    assert len(visible) == 1 and len(visible[0]["accounts"]) == 4
    source.write_text("{}")
    with pytest.raises(ValueError, match="输入变化"):
        iteration_board.trials(tmp_path, 3600051)


def test_comparison_requires_identical_original_account_and_no_phantom_increment():
    values = [
        {
            "size": s,
            "net": 6,
            "original": 5,
            "increment": 1,
            "rate": 6 / 34896,
            "beforeRate": 5 / 34896,
            "startWins": 25,
            "stressWins": 15,
        }
        for s in [1, 1.25, 1.5, 1.75, 2]
    ]
    monthly = [{**v, "profitable": 33} for v in values]
    leg = {"valid": True, "changed": False, "net": 0.01, "increment": 0.0}
    trial = {"minutes": 60, "accounts": [leg.copy() for _ in range(4)]}
    board = {
        "study": 146,
        "paper": True,
        "hours": 34896,
        "portfolio": values,
        "monthly": {"portfolio": monthly},
        "forward": [trial],
    }
    iteration_board.validate(board)
    monthly[3]["original"] += 0.1
    with pytest.raises(ValueError, match="原始对照不同"):
        iteration_board.validate(board)
    monthly[3]["original"] = 5
    trial["accounts"][-1]["increment"] = 0.02
    with pytest.raises(ValueError, match="相同成交"):
        iteration_board.validate(board)
