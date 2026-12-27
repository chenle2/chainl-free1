from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json
import csv
import math
import sys
from sim.group_ledger import verify, read
from sim.regime_observation import digest
from sim.forward_report import compare
from sim.forward_diagnosis import report
from sim.strategy_history import analyze
from sim.basket import utc
from sim.reconcile import recompute

BASE = Path("evaluations")
LIVE = BASE / "live"
RELEASE = BASE / "settled"
STUDY = RELEASE / "factor-study"
OUT = STUDY / "iteration/minute-fills"
LESSONS = Path("knowledge/cards")
ACCOUNTS = LIVE / "forward"
DESK = LIVE / "forward-desk"
EDITION = "9d7986f2cc05ac0e537666ea01a826be674e7511d1f7dc42debffab812bae3e8"
IDENTITY = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"
EXT = (".csv", ".json", ".jsonl", ".patch", ".py")
TABLES = (
    "family-coverage",
    "family-benchmark",
    "side-allocation",
    "loss-sources",
    "replacement-evidence",
    "rebalance-floor",
    "growth-budget",
    "gain-pullback",
    "hold-adjustment",
    "weak-long-history",
    "slow-average",
    "slow-schedule",
    "scoring-window",
    "complete-anchors",
    "funding-drag",
    "forecast-correction",
    "strategy-routing",
    "change-limit",
    "ranking-pace",
)
PLANS = (
    "entry-percentiles",
    "family-benchmark",
    "family-coverage",
    "fresh-comparison",
    "strategy-routing",
    "forecast-correction",
    "neutral-cap",
    "short-ordering",
    "intraday-clocks",
    "short-stress-live",
    "side-allocation",
    "forward-rebalance",
    "delay-validation",
    "rebalance-floor",
    "weak-long-history",
    "weak-long-review",
    "growth-budget",
    "complete-anchors",
    "slow-schedule",
    "scoring-window",
    "hold-adjustment",
    "weak-history-overlap",
    "loss-sources",
    "gain-pullback",
    "replacement-evidence",
    "slow-average",
    "funding-drag",
    "ake-substitute",
)
CODE = (
    "observed_clocks",
    "clock_effect",
    "decision_archive",
    "forward_cases",
    "forward_credits",
    "forward_lessons",
    "precise_open",
    "audit_forward",
    "delay_quotes",
    "delay_report",
    "weak_observation",
    "weak_replay",
    "weak_lesson",
    "switch_short",
    "short_plan",
    "sequential_book",
    "short_lesson",
    "capital_control",
    "cap_counterfactual",
    "leader_trim",
    "trim_lesson",
    "trim_review",
    "historical_trim_card",
    "rebalance_observed",
    "ticker_audit",
    "pair_sides",
    "paired_live",
    "day_audit",
    "live_start_gap",
    "review_market_baskets",
    "near_event",
    "neutral_core",
    "minute_table",
    "minute_store",
    "live_packet",
)


def check_sources():
    assert digest(ACCOUNTS / "trial.json") == IDENTITY
    definition = read(ACCOUNTS / "trial.json")
    assert definition["release"] == EDITION
    for name, check in definition["sources"].items():
        assert digest(STUDY / name) == check
    origin = RELEASE / "carry-share/before-early-replay"
    for folder in (origin, RELEASE):
        proof = read(folder / "source.sha256.json")
        assert proof["sha256"] == digest(folder / "chainl-paper-ac627d6.patch")
        if folder != RELEASE:
            assert proof["sha256"] == EDITION
        else:
            assert all(digest(Path(k)) == v for k, v in proof["files"].items())
    return origin, definition


def experiment_files(spec, key, through):
    chosen = {}

    def item(p, target=None):
        name = str(target or p)
        assert (
            not p.is_symlink()
            and p.is_file()
            and ".." not in Path(name).parts
            and not Path(name).is_absolute()
        )
        assert p.suffix in EXT or name == "AGENTS.md"
        if name in chosen:
            assert p == chosen[name]
        chosen[name] = p

    def directory(path):
        assert path.is_dir()
        for file in sorted(path.rglob("*")):
            if not file.is_file() or file.suffix not in EXT:
                continue
            if file.is_relative_to(DESK / "capital"):
                continue
            if file.is_relative_to(DESK) and file.name in ("opened.csv", "opened-legs.csv", "opened.json"):
                continue
            item(file)

    for f in ("forward", "forward-desk", "forward-review", "forward-diagnosis"):
        directory(LIVE / f)
    for name in ("strategy-history.json", "strategy-history.sha256.json"):
        item(LIVE / name)
    for f in ("forward", "market_reviews"):
        directory(LESSONS / f)
    for when in range(spec["start"], min(through + 3600, spec["end"]), 3600):
        directory(STUDY / "observations" / str(when))
    for archive in (LIVE / "indicative").iterdir():
        if archive.is_dir() and archive.name.isnumeric() and int(archive.name) >= spec["start"] * 1000:
            directory(archive)
    for f in (LIVE / "daily-audits").glob("d27-*.csv"):
        item(f)
    for i in range(3, int(key[-2:]) + 1):
        directory(LIVE / "daily-audits" / f"matched-d27-{i:02}")
    directory(LIVE / "evidence" / key)
    for name in TABLES:
        folder = OUT / name
        assert folder.is_dir()
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix in (".csv", ".json"):
                item(f)
    for f in PLANS:
        item(OUT / (f + ".json"))
    for f in spec["sources"]:
        item(STUDY / f)
    for f in CODE:
        item(STUDY / (f + ".py"))
    origin = RELEASE / "carry-share/before-early-replay"
    for f in ("chainl-paper-ac627d6.patch", "source.sha256.json"):
        item(RELEASE / f)
        item(origin / f, RELEASE / "source-releases" / EDITION[:12] / f)
    return chosen


def selection(spec, key, through):
    sources = experiment_files(spec, key, through)
    sources["AGENTS.md"] = Path("../AGENTS.md")
    return sources


def verify_directory(home, key, through):
    root = home / ACCOUNTS
    live = home / LIVE
    desk = home / DESK
    spec = read(root / "trial.json")
    status = verify(root)
    assert status["through"] == through and len(status["rows"]) == 18
    assert digest(root / "trial.json") == IDENTITY
    assert status["finished"] == (through == spec["end"])
    for file, expected in spec["sources"].items():
        assert digest(home / STUDY / file) == expected
    actual, _, _, _ = compare(root)
    review = report(root, desk, home / LESSONS / "forward")
    assert len(review["rows"]) == 18 * status["hours"]
    for folder, data in [("forward-review", actual), ("forward-diagnosis", review)]:
        marked = read(live / folder / "latest.json")
        assert marked["through"] == through
        source = live / folder / "snapshots" / str(through)
        body = read(source / "summary.json")
        assert digest(source / "summary.json") == marked["sha256"]
        assert all(body[k] == v for k, v in data.items())
        assert all(digest(source / k) == v for k, v in body["files"].items())
    assert analyze(home / OUT / "family-coverage", root) == read(live / "strategy-history.json")
    for t in range(spec["start"], min(through + 3600, spec["end"]), 3600):
        store = home / STUDY / "observations" / str(t)
        proof = read(store / "issued.json")
        receipt = read(store / "receipt.json")
        assert (
            digest(store / "issued.json") == receipt["sha256"]
            and proof["issued_ms"] <= receipt["received"] < t * 1000
        )
        assert all(digest(store / n) == code for n, code in proof["sha256"].items())
    collection = home / LESSONS / "market_reviews"
    with (collection / "cases.csv").open(encoding="utf-8-sig") as f:
        notes = list(csv.reader(f))[1:]
    articles = [
        json.loads(line)
        for f in collection.glob("*.jsonl")
        for line in f.read_text().splitlines()
        if line.strip()
    ]
    assert len(notes) == len(articles) == read(collection / "index.json")["case_count"]
    assert {(r[0], r[1], int(r[-1])) for r in notes} == {
        (a["card_id"], a["cycle"], a["meta"]["version"]) for a in articles
    }
    for old in (collection / "history").iterdir():
        if old.is_dir():
            assert old.name == digest(old / "cases.csv")
    evidence = live / "evidence" / key
    with (live / "daily-audits" / f"{key}-{status['hours']}.csv").open(encoding="utf-8-sig") as f:
        past = list(csv.reader(f))[1:]
    assert len(past) == 24
    for line in past:
        account = read(evidence / line[0] / "paper.json")
        settled = recompute(evidence, line[0])
        assert account["mark"]["time"] == through and not settled["invalid"]
        net = math.fsum(
            math.fsum(r["pnl"].values()) for r in account["hours"] if spec["start"] <= r["start"] < through
        )
        assert abs(net - float(line[4])) < 1.0e-6
    return len(review["rows"]), len(notes)


def assemble(key):
    assert key[:4] == "d27-" and 3 <= int(key[-2:]) <= 14
    origin, spec = check_sources()
    status = verify(ACCOUNTS)
    through = spec["start"] + (int(key[-2:]) - 2) * 3600
    assert status["through"] == through
    files = selection(spec, key, through)
    contents = {k: digest(p) for k, p in sorted(files.items())}
    meta = dict(
        trial=IDENTITY,
        experiment=EDITION,
        dashboard=read(RELEASE / "source.sha256.json")["sha256"],
        base=read(origin / "source.sha256.json")["base"],
        paper=True,
        hours=status["hours"],
        start=utc(spec["start"]),
        through=utc(through),
        end=utc(spec["end"]),
        finished=status["finished"],
        checked=18,
        existing=24,
        details="含模拟账户与行情原始凭据、复算结果、代码补丁和历史汇总。多年原始分钟行情、逐次独立回放路径及第三方依赖保留在研究目录。",
        files=contents,
    )
    target = BASE / ("chainl-forward.zip" if status["finished"] else f"chainl-forward-{key}.zip")
    temp = target.with_suffix(".partial")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for n, f in sorted(files.items()):
            z.write(f, n)
        z.writestr("verification.json", json.dumps(meta, ensure_ascii=False, allow_nan=False, sort_keys=True))
    with TemporaryDirectory() as location, ZipFile(temp) as z:
        assert (
            z.testzip() is None
            and len(z.infolist()) == len(contents) + 1
            and json.loads(z.read("verification.json")) == meta
        )
        assert all(sha256(z.read(k)).hexdigest() == v for k, v in contents.items())
        z.extractall(location)
        rows, notes = verify_directory(Path(location), key, through)
    temp.replace(target)
    print(target, len(contents), rows, notes, target.stat().st_size, digest(target))


if __name__ == "__main__":
    assemble(sys.argv[1])
