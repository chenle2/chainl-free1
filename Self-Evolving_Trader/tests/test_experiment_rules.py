import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiment_rules import INDEX, MANIFEST, freeze, read_rules, verify

PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parents[1] / "experiment_rules.py"


def test_index_covers_project_rules():
    files = read_rules(PROJECT)
    checklists = {p.relative_to(PROJECT).as_posix() for p in (PROJECT / "principles").glob("*.md")}
    assert checklists and set(files) == {INDEX, *checklists}


def test_experiment_keeps_original_rules_when_source_changes(tmp_path):
    root = tmp_path / "source"
    for name, content in read_rules(PROJECT).items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    prior = tmp_path / "before"
    new = tmp_path / "after"
    subprocess.run([sys.executable, SCRIPT, "freeze", root, prior], check=True)
    original = verify(prior)
    changed = next(iter(sorted((root / "principles").glob("*.md"))))
    changed.write_text(changed.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert freeze(root, prior, "实验开始") == original
    assert freeze(root, new, "实验开始")["revision"] != original["revision"]
    (root / INDEX).unlink()
    result = subprocess.run(
        [sys.executable, SCRIPT, "verify", prior], check=True, capture_output=True, text=True
    )
    assert result.stdout.split()[0] == original["revision"]


def test_prior_single_file_and_modified_archive(tmp_path):
    (tmp_path / INDEX).write_text("第一版", encoding="utf-8")
    archive = tmp_path / "trial"
    metadata = freeze(tmp_path, archive, "历史版本")
    assert metadata["files"].keys() == {INDEX}
    (archive / INDEX).write_text("第二版", encoding="utf-8")
    with pytest.raises(ValueError):
        freeze(tmp_path, archive, "实验开始")
    assert json.loads((archive / MANIFEST).read_bytes()) == metadata


def test_missing_subsection_does_not_publish_partial_rules(tmp_path):
    (tmp_path / INDEX).write_text("[复盘](principles/missing.md)", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        freeze(tmp_path, tmp_path / "run", "实验开始")
    assert not (tmp_path / "run").exists()


def test_modified_subsection_breaks_verification(tmp_path):
    archive = tmp_path / "run"
    freeze(PROJECT, archive, "实验开始")
    item = next((archive / "principles").glob("*.md"))
    item.write_bytes(item.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        verify(archive)
