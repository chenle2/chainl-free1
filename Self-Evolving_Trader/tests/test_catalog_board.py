from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.candidate_archive import REGISTRY, read
from sim.catalog_board import compact, snapshot, validate


def test_archived_candidates_include_evidence_and_do_not_grant_execution():
    folder = Path(__file__).resolve().parents[1]
    catalog = read(folder / REGISTRY)
    projected = compact(catalog)
    validate(projected)
    assert projected["passed"] == 3
    assert len(json.dumps(projected, ensure_ascii=False).encode()) < 57000
    assert projected["exception"]["events"] == 1
    first = next(r for r in projected["cases"] if r["id"] == 3006)
    assert first["risk"] == 4 and first["robust"] < 16
    assert first["results"][1][0] == pytest.approx(564.6499, abs=1e-4)
    assert first["results"][0][6] == 3 and first["restarts"][1] == 70
    assert first["why"] and first["next"] and not first["changed"]
    first["results"][1][1] = -1
    with pytest.raises(ValueError):
        validate(projected)


def test_before_archive_or_not_a_research_candidate(tmp_path):
    assert snapshot(tmp_path, tmp_path, 0) is None
    validate(None)
    data = compact(read(Path(__file__).resolve().parents[1] / REGISTRY))
    data["adopted"] = True
    with pytest.raises(ValueError):
        validate(data)
