from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import re, hashlib, json, fcntl
from sim.execution_prices import SampledPrices
from sim.group_ledger import frozen
from sim.basket import utc
from sim.rate_audit import write_csv
from assemble import ROOT


class ArchiveLevels:
    def __init__(self, source, tag):
        self.tag = tag
        self.sources = source
        self.audit = []

    def get(self, stamp, symbol, quantity, lag):
        _, base = self.sources[0]
        point = base.get(stamp, symbol, quantity, lag)
        if point and point[2] == "book":
            return point
        for name, table in self.sources[1:]:
            quote = table.get(stamp, symbol, quantity, lag)
            if not quote:
                continue
            if point and quote[2] == "book" and point[2] != "book":
                self.audit.append(
                    [
                        self.tag,
                        utc(stamp),
                        symbol,
                        quantity,
                        lag,
                        name,
                        *point,
                        *quote,
                        (quote[0] - point[0]) * quantity,
                    ]
                )
            if point is None:
                point = quote
        return point

    def report(self):
        write_csv(
            ROOT / (self.tag + "-substitution.csv"),
            [
                "批次",
                "决策",
                "合约",
                "数量",
                "延迟",
                "追加来源",
                "原价格",
                "原时点",
                "原方式",
                "新价格",
                "新时点",
                "新方式",
                "价格差额",
            ],
            self.audit,
        )
        print("追加报价", len(self.audit), self.audit[:1])


def layered(tag):
    return replay_sources(tag, "-sources-frozen.json")


def replay_sources(tag, suffix):
    match = re.fullmatch(r"year(roll|blend)([1-9][0-9]*)", tag)
    assert match
    group, iteration = match.group(1), int(match.group(2))
    folders = defaultdict(list)
    for kind in ("depth-check", "tape-check"):
        for folder in sorted(Path("evaluations").rglob(kind)):
            parent = folder.parent.name
            key = 0
            if parent.startswith("week2026"):
                continue
            bucket = re.fullmatch(r"year(roll|blend)([1-9][0-9]*)-(?:depth|tape)", parent)
            if bucket:
                series, i = bucket.group(1), int(bucket.group(2))
                if series == "roll" and i == 1:
                    key = 0
                elif series != group or i >= iteration:
                    continue
                else:
                    key = i
            for file in sorted(folder.glob("*_2026-*.json")):
                if file.stem[-10:] >= "2026-12-25":
                    continue
                folders[key].append(file)
    proof = {}
    sources = []
    for level, paths in sorted(folders.items()):
        sample = SampledPrices()
        sha = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            sha.update(str(path).encode() + hashlib.sha256(raw).digest())
            sample.add(json.loads(raw))
        sources.append((level, sample))
        proof[str(level)] = dict(count=len(paths), hash=sha.hexdigest())
    assert sources[0][0] == 0
    with (ROOT / (tag + "-verify.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen(ROOT / (tag + suffix), proof)
    print("报价来源", tag, [(k, count["count"]) for k, count in proof.items()], flush=True)
    return ArchiveLevels(sources, tag)
