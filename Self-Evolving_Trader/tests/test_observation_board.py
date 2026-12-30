from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pytest

from sim.observation_board import family_event, validate


def save(path, item):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(item))
    return sha256(path.read_bytes()).hexdigest()


def test_model_observation_separates_missing_forecast_order_and_grade(tmp_path):
    t = 1798606800
    view = tmp_path / "live/fresh-families-211" / str(t)
    view.mkdir(parents=True)
    other = tmp_path / "live/forward-margin-183" / str(t)
    actual = t * 1000
    assert family_event(tmp_path, t, "plan", actual - 1)["state"] == "待准备"
    assert family_event(tmp_path, t, "plan", actual)["before"] is None
    history = save(other / "history.json", {"issued": actual - 9000})
    stable = np.zeros((2, 20))
    varied = stable.copy()
    varied[-1, -1] = 0.2
    file = view / "observations.npz"
    np.savez(file, clock=np.array([t - 3600, t]), persistent=stable, expansion=varied)
    source = save(
        view / "forecast.json",
        {
            "t": t,
            "known": actual - 8000,
            "source": history,
            "hours": 2,
            "series": sha256(file.read_bytes()).hexdigest(),
            "paper": True,
            "researchOnly": False,
            "plan": "plan",
            "changed": 1,
            "weights": {"56": varied[-1].tolist(), "36": stable[-1].tolist()},
        },
    )
    assert family_event(tmp_path, t, "plan", actual - 8001)["hours"] is None
    row = family_event(tmp_path, t, "plan", actual - 8000)
    assert row["different"] == 1 and row["shares"] and row["state"] == "已登记"
    ref = save(other / "orders.json", {"published": actual + 842000})
    start = t + 900
    order = save(
        view / "orders.json",
        {
            "time": actual + 845000,
            "forecast": source,
            "reference": ref,
            "plan": "plan",
            "paper": True,
            "start": start,
        },
    )
    assert family_event(tmp_path, t, "plan", actual + 844999)["ordersAt"] is None
    assert family_event(tmp_path, t, "plan", start * 1000)["state"] == "观察中"
    accounts = {k: {"execution": "same", "value": {"net": 0.11}} for k in ("56", "36")}
    receipt = save(view / "books-60.json", {"first": actual + 4500050})
    available = actual + 4510000
    save(
        view / "report.json",
        {
            "orders": order,
            "known": available,
            "plan": "plan",
            "start": start,
            "paper": True,
            "ready": True,
            "entry": start * 1000 + 400,
            "finish": actual + 4500050,
            "files": {"books-60.json": receipt},
            "accounts": [{"mm": 0.05, "accounts": accounts, "changed": False, "valid": True, "increment": 0}],
        },
    )
    assert family_event(tmp_path, t, "plan", available - 1)["increment"] is None
    final = family_event(tmp_path, t, "plan", available)
    assert final["after"] == final["before"] == 0.11 and final["increment"] == 0
    packet = {
        "study": 211,
        "paper": True,
        "events": [final] + [family_event(tmp_path, t - i * 14400, "plan", actual) for i in range(1, 5)],
    }
    validate(packet)
    final["increment"] = 0.11
    with pytest.raises(ValueError):
        validate(packet)
    save(view / "books-60.json", {"first": None})
    with pytest.raises(ValueError, match="凭据"):
        family_event(tmp_path, t, "plan", available)


def test_validated_duration_only_reports_paired_change(tmp_path):
    rows = [family_event(tmp_path, 1798606800 + i * 14400, "plan", 0) for i in range(5)]
    outcomes = [
        {
            "name": str(i),
            "net": [0.2, 0.3, 0.6],
            "change": [0, 0.1, 0.4],
            "complete": True,
            "repeat": "0" if i else None,
        }
        for i in range(4)
    ]
    panel = {
        "paper": True,
        "study": 211,
        "events": rows,
        "duration": {"start": 0, "end": 21600000, "hours": 6, "rows": outcomes},
    }
    validate(panel)
    outcomes[1]["change"][2] = 0.6
    with pytest.raises(ValueError, match="跨期"):
        validate(panel)
