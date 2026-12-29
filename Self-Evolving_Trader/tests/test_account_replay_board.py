from __future__ import annotations

import json

import pytest

from sim.account_replay_board import (
    depth_history,
    forward_point,
    outcome,
    validate_replays,
)
from sim.group_ledger import frozen, read
from sim.regime_observation import digest


def test_history_accounts_have_same_cohort_and_missing_does_not_mean_zero():
    samples = []
    for t in (3600, 7200, 10800):
        for mode in (0, 1):
            estimate = t / 3600
            samples.append(
                {
                    "方案": mode,
                    "时点": t,
                    "杠杆": 2,
                    "上限": 1.8,
                    "维护率": 0.05,
                    "参与比例": 1,
                    "问题": "缺首档" if t == 7200 and mode == 0 else "",
                    "开仓": 1,
                    "名义额": 72,
                    "手续费": 0.10,
                    "资金费": -0.02,
                    "毛额": estimate + 0.08,
                    "净额": estimate,
                    "延迟秒": 0,
                    "完结": (t + 4500) * 1000,
                    "每小时": estimate,
                }
            )
    result = depth_history(samples, [0, 1], 1, 3)
    assert result["complete"] == 2 and all(r["net"] == 4 for r in result["rows"])
    assert outcome([10, 10, 0, 12]) == {"streak": 2, "count": 3, "net": 32}
    with pytest.raises(ValueError):
        depth_history(samples + samples[:1], [0, 1], 1, 3)
    samples[-1]["每小时"] = 1.0
    with pytest.raises(ValueError):
        depth_history(samples, [0, 1], 1, 3)


def test_public_timeline_never_imports_later_intent_or_missing_exit(tmp_path):
    t = 86300
    path = tmp_path / "live/forward-margin-183" / str(t)
    frozen(
        path / "history.json",
        {
            "issued": t * 1000 - 1,
            "data": {"cutoff": t - 3600},
            "t": t,
            "plan": "first",
            "paper": True,
            "files": {},
        },
    )
    (path / "minutes.npz").write_bytes(b"bars")
    frozen(
        path / "intent.json",
        {
            "issued": (t + 724) * 1000,
            "history": digest(path / "history.json"),
            "minutes": digest(path / "minutes.npz"),
            "plan": "first",
        },
    )

    def phase(delay):
        return forward_point(tmp_path, t, (t + delay) * 1000, {}, "first", "second")

    assert phase(-10)["status"] == "待准备"
    assert phase(722)["status"] == "准备完成"
    assert phase(724)["status"] == "已登记信号"
    assert phase(901)["net"] is None and phase(901)["status"] == "缺少事前定价"
    item = read(path / "intent.json")
    item["issued"] = (t + 850) * 1000
    (path / "intent.json").write_text(json.dumps(item))
    with pytest.raises(ValueError):
        phase(851)
    with pytest.raises(ValueError):
        validate_replays({"depth": {"paper": True, "forecast": [phase(720)] * 6}})
