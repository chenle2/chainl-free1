from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory


INDEX = "AGENTS.md"
MANIFEST = "principles.json"


def read_rules(root: Path) -> dict[str, bytes]:
    index = root / INDEX
    if index.is_symlink() or (root / "principles").is_symlink():
        raise ValueError("原则目录和索引必须位于项目内")
    body = index.read_bytes()
    if not body.strip():
        raise ValueError("原则索引为空")
    files = {INDEX: body}
    links = re.findall(r"\]\((principles/[^)]+)\)", body.decode("utf-8"))
    for link in links:
        name = link.split("#", 1)[0]
        path = root / name
        if not re.fullmatch(r"principles/[\w.-]+\.md", name) or path.is_symlink():
            raise ValueError(f"专项原则路径无效 {name}")
        content = path.read_bytes()
        if not content.decode("utf-8").strip():
            raise ValueError(f"专项原则为空 {name}")
        files[name] = content
    return files


def fingerprints(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}


def revision(files: dict[str, str]) -> str:
    body = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def verify(root: Path) -> dict:
    record = root / MANIFEST
    if record.is_symlink():
        raise ValueError("原则清单不能是符号链接")
    data = json.loads(record.read_bytes())
    actual = fingerprints(read_rules(root))
    if data["files"] != actual or data["revision"] != revision(actual):
        raise ValueError("原则快照与归档摘要不一致")
    return data


def freeze(project: Path, destination: Path, stage: str) -> dict:
    if destination.exists():
        return verify(destination)
    files = read_rules(project)
    hashes = fingerprints(files)
    data = dict(revision=revision(hashes), files=hashes, stage=stage, captured_ms=time.time_ns() // 1_000_000)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "rules"
        for name, content in files.items():
            output = pending / name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(content)
        (pending / MANIFEST).write_text(
            json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8"
        )
        verify(pending)
        try:
            pending.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return verify(destination)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    save = commands.add_parser("freeze")
    save.add_argument("project", type=Path)
    save.add_argument("destination", type=Path)
    save.add_argument("--stage", default="实验开始")
    commands.add_parser("verify").add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        result = verify(args.destination)
    else:
        result = freeze(args.project, args.destination, args.stage)
    print(result["revision"], len(result["files"]), result["stage"])


if __name__ == "__main__":
    main()
