from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import json
import csv
import math
import sys
from sim.recent import standings
from sim.regime_observation import digest
from sim.group_ledger import read, verify
from sim.basket import utc
from live_packet import (
    BASE,
    LIVE,
    RELEASE,
    STUDY,
    OUT,
    ACCOUNTS,
    EDITION,
    IDENTITY,
    EXT,
    check_sources,
    experiment_files,
    verify_directory,
)

EXTRA = (
    "compare_groups",
    "constant_sides",
    "grade_constant",
    "weak_recurrence",
    "weak_recurrence_check",
    "weak_recurring_test",
    "repeat_lesson",
    "live_packet_final",
    "compare_recorded",
    "saved_trades",
    "flow_reversal",
    "flow_alternatives",
    "flow_lesson",
    "turn_impact",
    "turn_engine",
    "turn_history_report",
    "allocation_scale",
    "scale_report",
    "scale_verification",
    "plan_2022",
    "cash_replay_2022",
    "fit_2022",
    "normalized_2022",
    "minute_cash_2022",
    "minute_review_2022",
    "collect_2022",
    "adjacent_2022",
    "record_2022",
    "checking_tape_2022",
    "unusual_records_2022",
    "filter_amounts",
    "missing_2022",
    "integrity_2022",
    "luna_settlement",
    "luna_groups",
    "deadline_luna",
    "audit_cash_2022",
    "live_packet_check",
    "assessment_period",
    "budget_comparison_22",
    "budget_verification_22",
    "sizing_forward",
    "interrupted_inputs",
    "exit_check",
    "observed_winter",
    "compare_available_22",
    "live_evidence",
    "joint_plan",
    "joint_simulation",
    "late_adjusted",
    "netting_audit",
    "shared_ledger",
    "combine_volumes",
    "capital_catalog",
    "verified_paper_pack",
)


def extended(files, tag):
    def insert(p):
        assert (
            p.is_file()
            and not p.is_symlink()
            and not p.is_absolute()
            and ".." not in p.parts
            and p.suffix in EXT
        )
        files[str(p)] = p

    for n in EXTRA:
        insert(STUDY / (n + ".py"))
    for n in ("preserve-sides", "turn-activity"):
        insert(OUT / (n + ".json"))
        for f in (OUT / n).iterdir():
            if f.suffix in (".csv", ".json"):
                insert(f)
    for q in (LIVE / "funds").rglob("*"):
        if q.is_file() and q.suffix in EXT:
            insert(q)
    for tag_name in (
        "small-book-delay",
        "combined-orders",
        "net-positions-budget",
        "sizing-early",
        "early-budget-live",
        "observed-turns-2022",
        "missing-position-exit",
    ):
        insert(OUT / (tag_name + ".json"))
    for scope, name, field in [
        ("capacity-check", "horizon.json", "files"),
        ("stress-2022/complete-signal", "summary.json", "tables"),
        ("stress-2022/sizing", "assessment.json", "files"),
        ("missing-position-exit", "results.json", "outputs"),
        ("net-positions-budget", "conclusion.json", "outputs"),
    ]:
        folder = OUT / scope
        proof = folder / name
        if not proof.is_file():
            if tag == "d27-14":
                raise ValueError(f"复核材料尚未生成 {scope}")
            continue
        manifest = read(proof)
        assert all(digest(folder / k) == v for k, v in manifest[field].items())
        for f in folder.iterdir():
            if f.suffix in (".csv", ".json"):
                insert(f)
        if scope in ("missing-position-exit", "net-positions-budget"):
            for sub in folder.glob("*/manifest.json"):
                insert(sub)
    for hour in range(3, int(tag[-2:]) + 1):
        k = f"d27-{hour:02}"
        for folder in (LIVE / "evidence" / k, LIVE / "daily-audits" / ("groups-" + k)):
            assert folder.is_dir()
            for f in folder.rglob("*"):
                if f.is_file() and f.suffix in EXT:
                    insert(f)
    for file in ("source.sha256.json", "chainl-paper-ac627d6.patch"):
        insert(RELEASE / "history" / "b0f18c4ec94e" / file)
        insert(RELEASE / "history" / "54bd6b3e7a91" / file)
        insert(RELEASE / "history" / "d47a2b7b14e0" / file)
    for name, proof, approved in [
        ("capacity-check", "manifest.json", "files"),
        ("stress-2022", "paths/review.json", "outputs"),
    ]:
        insert(OUT / (name + ".json"))
        folder = OUT / name
        f = folder / proof
        if not f.exists():
            if tag == "d27-14":
                raise ValueError("缺少历史复核 " + name)
            continue
        report = read(f)
        assert all(digest(f.parent / k) == v for k, v in report[approved].items())
        insert(f)
        for k in report[approved]:
            insert(f.parent / k)
        if name == "stress-2022":
            for data in (
                folder,
                folder / "paths",
                folder / "settlement",
                folder / "strategy-inputs",
                folder / "fits-corrected",
                folder / "fits-original",
            ):
                for source in data.iterdir():
                    if source.is_file() and source.suffix in (".csv", ".json"):
                        insert(source)
        else:
            for sub in sorted(folder.iterdir()):
                if sub.is_dir() and (sub / "summary.json").is_file():
                    insert(sub / "summary.json")
    for name in (
        "partition_liquidity",
        "capacity_order_check",
        "legacy_assessment",
        "breadth_review",
        "recovery_order",
        "breadth_lesson",
        "decision_precedents",
        "decision_clock",
        "breadth_memory",
        "breadth_segment",
        "breadth_compare",
        "compare_receipts",
        "gain_proposal",
        "paper_actions_archive",
        "gain_trial",
        "gain_integration",
        "gain_lesson",
        "continuous_advice",
        "review_duration",
        "review_continuation",
        "review_value",
        "winner_flow",
        "winner_orders",
        "winner_history",
        "winner_value",
        "volatility_timing",
        "scheduled_risk",
        "risk_comparison",
        "continuous_lesson",
        "late_assessment",
        "late_value",
        "continuous_paper_pack",
        "sampled_drawdown",
        "matching_lots",
        "lot_proposal_source",
        "conditional_allocation",
        "allocation_paths",
        "allocation_report",
        "expiry_signal",
        "expiry_history",
        "expiry_outcomes",
        "equal_exposure",
        "timing_portfolio",
        "allocation_timing",
        "return_context",
        "return_effect",
        "review_complete",
        "selected_short",
        "short_target",
        "selective_paths",
        "selective_results",
        "resumption_lesson",
        "settlement_basis",
        "study_timing",
        "parallel_measure",
        "balanced_measure",
        "compare_workers",
        "allocation_components",
        "allocation_audit",
        "budget_match_live",
        "outcome_notes",
        "live_assessment",
        "audited_replay",
    ):
        insert(STUDY / (name + ".py"))
    for name in (
        "breadth-memory",
        "rising-breadth",
        "capacity-sharing",
        "gain-concentration",
        "dominant-asset",
        "continuous-advice",
        "review-horizons",
        "winner-follow",
        "planned-volatility",
        "against-shorts",
        "recheck-before-entry",
        "discrete-reduction",
        "review-allocation",
        "late-signals",
        "allocation-timing",
        "return-warning",
        "selective-short-review",
    ):
        insert(OUT / (name + ".json"))
    for key in ("original.hour*.json", "original.paired*.json"):
        for source in (LIVE / "iterations").glob(key):
            insert(source)
    for name, field, manifest in (
        ("capacity-sharing", "files", "verified.json"),
        ("breadth-memory", "tables", "receipt.json"),
    ):
        folder = OUT / name
        if not (folder / "review.json").is_file():
            assert tag != "d27-14"
            continue
        info = read(folder / "review.json")
        assert all(digest(folder / file) == v for file, v in info[field].items())
        insert(folder / "review.json")
        for file in info[field]:
            insert(folder / file)
        for f in folder.glob("*/" + manifest):
            insert(f)
    insert(OUT / "allocation-components.json")
    insert(OUT / "allocation-components-follow.json")
    components = OUT / "allocation-components"
    for name in ("evidence.json", "timing.csv", "analysis.json"):
        insert(components / name)
    for name in read(components / "analysis.json")["files"]:
        insert(components / name)
    for name in components.glob("*/validated.json"):
        insert(name)
    runtime = OUT / "iteration-speed"
    for f in runtime.iterdir():
        if f.is_file() and f.suffix in (".csv", ".json"):
            insert(f)
    for f in (OUT / "selective-short-review/performance").glob("*/*.json"):
        if (runtime / ("measured-" + f.parent.name + ".json")).is_file() or (
            (runtime / "benchmark.json").is_file()
            and f.parent.name in read(runtime / "benchmark.json")["records"]
        ):
            insert(f)
            insert(f.with_name("work.csv"))
    short = OUT / "selective-short-review"
    if (short / "checked.json").is_file():
        insert(short / "checked.json")
        for file in read(short / "checked.json")["files"]:
            insert(short / file)
        for file in short.glob("*/manifest.json"):
            insert(file)
    balanced = OUT / "allocation-timing"
    if (balanced / "result.json").is_file():
        insert(balanced / "result.json")
        for value in read(balanced / "result.json")["files"]:
            insert(balanced / value)
        for value in balanced.glob("*/receipt.json"):
            insert(value)
    record = OUT / "late-signals"
    if (record / "review.json").is_file():
        insert(record / "review.json")
        for item in read(record / "review.json")["tables"]:
            insert(record / item)
        for item in record.glob("*/registry.json"):
            insert(item)
    study = OUT / "review-allocation"
    if (study / "assessment.json").is_file():
        insert(study / "assessment.json")
        for item in read(study / "assessment.json")["files"]:
            insert(study / item)
        for item in study.glob("*/verified.json"):
            insert(item)
    volatility = OUT / "planned-volatility"
    if (volatility / "report.json").is_file():
        insert(volatility / "report.json")
        for item in read(volatility / "report.json")["files"]:
            insert(volatility / item)
        for item in volatility.glob("*/verified.json"):
            insert(item)
    winners = OUT / "winner-follow"
    if (winners / "verified.json").is_file():
        insert(winners / "verified.json")
        for item in read(winners / "verified.json")["tables"]:
            insert(winners / item)
        for item in winners.glob("*/receipt.json"):
            insert(item)
    extended_horizon = OUT / "review-horizons"
    if (extended_horizon / "verified.json").exists():
        insert(extended_horizon / "verified.json")
        for f in read(extended_horizon / "verified.json")["files"]:
            insert(extended_horizon / f)
        for f in extended_horizon.glob("*/index.json"):
            insert(f)
    library = Path("knowledge/cards/portfolio")
    insert(library / "index.json")
    for file in (LIVE / "forward-desk/plans").glob("*.json"):
        key = read(file)["archive"]["portfolio"]
        old = library / "index.json"
        if digest(old) != key:
            old = library / "history" / (key + ".json")
        assert digest(old) == key
        insert(old)
        snapshot = read(old)
        for name, sha in snapshot["files"].items():
            evidence = library / snapshot["collection"] / name
            assert digest(evidence) == sha
            insert(evidence)
    for file in (LIVE / "forward-desk/legacy-prices",):
        assert (file / "confirmed.json").is_file()


def inspect_continuous(root, through):
    desk = root / LIVE / "forward-desk"
    simulation = desk / "continuous-review"
    plan = read(root / OUT / "continuous-advice.json")
    initial = plan["design"]["start"]
    first = plan["design"]["first"]
    assert first == 1798365600 and plan["issued_ms"] < first * 1000
    assert all(digest(root / f) == sha for f, sha in plan["sources"].items())
    for stamp in range(1798362000, through + 1, 3600):
        folder = simulation / str(stamp)
        checked = read(folder / "verified.json")
        assert checked["terms"] == digest(root / OUT / "continuous-advice.json")
        assert (
            checked["code"] == digest(root / STUDY / "continuous_advice.py") and checked["through"] == stamp
        )
        assert all(digest(root / file) == v for file, v in checked["source"].items())
        assert all(digest(folder / file) == v for file, v in checked["tables"].items())
        assert checked["rows"] == 90 * ((stamp - initial) // 3600)

        def read_table(stem):
            with (folder / (stem + ".csv")).open(encoding="utf-8-sig") as f:
                return list(csv.reader(f))[1:]

        rows = read_table("accounts")
        compare = read_table("comparisons")
        actions = read_table("events")
        assert len(rows) == len(compare) == (270 if stamp > first else 90)
        assert len(actions) == checked["rows"]
        for row in rows:
            assert abs(float(row[7]) - float(row[8]) * int(row[5])) < 1.0e-6
            assert abs(float(row[7]) - float(row[15]) + math.fsum(float(v) for v in row[11:15])) < 1.0e-6
        for row in compare:
            assert abs(float(row[8]) - float(row[9]) * int(row[5])) < 1.0e-6
            assert abs(float(row[8]) - math.fsum(float(v) for v in row[13:])) < 1.0e-6
            assert abs(float(row[8]) - float(row[11]) + float(row[12])) < 1.0e-6
        if first <= stamp < 1798380000:
            issue = read(simulation / f"issued/{stamp}.json")
            assert issue["source"] == digest(desk / f"plans/{stamp}.json")
            assert len(issue["decisions"]) == 90 and issue["published"] < stamp * 1000
            assert all(digest(root / f) == h for f, h in issue["seen"].items())
            assert issue["code"] == checked["code"]
            for entry in issue["decisions"]:
                assert entry["at"] == stamp and entry["cutoff"] == stamp - 3600
                if entry["prior"]:
                    assert entry["history_end"] <= entry["cutoff"] and entry["activated"] < issue["published"]
        if stamp in (1798365600, 1798369200, 1798380000):
            folder = desk / "winner-reduction" / str(stamp)
            case = read(folder / "verification.json")
            assert case["decision"] == first and case["through"] == stamp
            assert case["design"] == digest(root / OUT / "gain-concentration.json")
            assert case["prior"] == digest(desk / "winner-reduction/plans.json")
            assert case["code"] == digest(root / STUDY / "gain_trial.py")
            assert case["tables"]["fills.csv"] == digest(desk / f"winner-reduction/{first}/fills.csv")
            assert all(digest(folder / f) == v for f, v in case["tables"].items())
            assert all(digest(root / f) == v for f, v in case["ledger"].items())
            assert len(read_table("accounts")) + case["issues"] == 114
    folder = desk / "quote-confirmation"
    analysis = read(root / OUT / "recheck-before-entry.json")
    for stamp in range(1798365600, through + 1, 3600):
        if stamp < 1798380000:
            trigger = read(folder / f"plans/{stamp}.json")
            assert trigger["design"] == digest(root / OUT / "recheck-before-entry.json")
            assert trigger["version"] == digest(root / STUDY / "late_assessment.py")
            assert (trigger["issued"] < stamp * 1000) == (stamp > 1798365600)
            assert all(digest(root / f) == v for f, v in trigger["source"].items())
        settled = read(folder / f"{stamp}/verified.json")
        assert settled["until"] == stamp and settled["program"] == digest(root / STUDY / "late_value.py")
        assert all(digest(root / f) == v for f, v in settled["seen"].items())
        assert all(digest(folder / str(stamp) / f) == v for f, v in settled["tables"].items())
    assert all(digest(root / f) == v for f, v in analysis["sources"].items())
    for stamp in range(1798365600, through + 1, 3600):
        snap = simulation / f"snapshots/{stamp}"
        checking = read(snap / "verified.json")
        assert checking["program"] == digest(root / STUDY / "sampled_drawdown.py")
        assert checking["through"] == stamp and all(
            digest(root / f) == sha for f, sha in checking["inputs"].items()
        )
        assert all(digest(snap / f) == sha for f, sha in checking["tables"].items())
        with (snap / "intrahour.csv").open(encoding="utf-8-sig") as stream:
            pieces = list(csv.DictReader(stream))
        assert len(pieces) == 90 * ((stamp - initial) // 3600)
        assert sum(r["期中和末值异号"] == "1" and r["版本"] == "0" for r in pieces) == checking["opposite"]
        with (snap / "summary.csv").open(encoding="utf-8-sig") as stream:
            intervals = list(csv.DictReader(stream))
        assert all(float(r["观测回撤"]) + 1.0e-7 >= float(r["整点回撤"]) for r in intervals)
        if stamp in (1798365600, 1798369200, 1798380000):
            lots = desk / "winner-reduction/step-matching"
            chosen = read(lots / "alternative.json")
            assert chosen["program"] == digest(root / STUDY / "lot_proposal_source.py")
            assert chosen["terms"] == digest(root / OUT / "discrete-reduction.json")
            checked = read(lots / f"{stamp}/status.json")
            assert checked["code"] == digest(root / STUDY / "matching_lots.py")
            assert checked["proposal"] == digest(lots / "alternative.json")
            assert checked["records"]["receipts.csv"] == digest(lots / "1798365600/receipts.csv")
            assert all(digest(lots / str(stamp) / k) == v for k, v in checked["records"].items())
    if through >= 1798369200:
        need = read(root / OUT / "return-warning.json")
        assert need["issued_ms"] < 1798369200 * 1000 and all(
            digest(root / k) == v for k, v in need["sources"].items()
        )
        controls = desk / "warning-review"
        reset = read(controls / "proof.json")
        assert reset["program"] == digest(root / STUDY / "return_context.py") and reset["design"] == digest(
            root / OUT / "return-warning.json"
        )
        assert all(digest(root / k) == v for k, v in reset["sources"].items())
        assert all(digest(controls / k) == v for k, v in reset["tables"].items())
        for when in (1798369200, 1798372800, 1798380000):
            if through < when:
                continue
            settlement = controls / str(when)
            resolved = read(settlement / "verification.json")
            assert resolved["through"] == when and resolved["script"] == digest(
                root / STUDY / "return_effect.py"
            )
            assert resolved["plan"] == digest(root / OUT / "return-warning.json")
            assert all(digest(root / f) == v for f, v in resolved["known"].items())
            assert all(digest(settlement / k) == v for k, v in resolved["files"].items())
            assert resolved["files"]["orders.csv"] == digest(controls / "1798369200/orders.csv")
    for timepoint in (1798372800, 1798380000):
        if timepoint > through:
            continue
        explanation = read(desk / "notes" / f"resumption-{timepoint}.json")
        assert explanation["code"] == digest(root / STUDY / "resumption_lesson.py")
        assert all(digest(root / k) == h for k, h in explanation["data"]["evidence"].items())
    for close in (1798369200, 1798380000):
        if through < close:
            continue
        observations = desk / f"valuation-reference/{close}"
        statement = read(observations / "verified.json")
        assert (
            statement["program"] == digest(root / STUDY / "settlement_basis.py")
            and statement["through"] == close
        )
        assert all(digest(root / f) == v for f, v in statement["inputs"].items())
        assert all(digest(observations / f) == v for f, v in statement["tables"].items())
        assert statement["matched"] >= 20 * ((close - 1798336800) // 3600 - 1)
    for now in (1798376400, 1798380000):
        if now > through:
            continue
        folder = desk / "readiness" / str(now)
        metric = read(folder / "verified.json")
        assert metric["through"] == now and metric["live"] is False
        assert metric["code"] == digest(root / STUDY / "live_assessment.py")
        assert all(digest(root / k) == v for k, v in metric["sources"].items())
        assert all(digest(folder / k) == v for k, v in metric["files"].items())
    if through == 1798380000:
        economic_note = read(desk / "notes/review-findings-1798380000.json")
        assert economic_note["code"] == digest(root / STUDY / "outcome_notes.py")
        assert len(economic_note["data"]["items"]) == 2
        assert all(digest(root / name) == value for name, value in economic_note["data"]["evidence"].items())
    if through >= 1798372800:
        labels = root / OUT / "allocation-components"
        timing_row = read(labels / "evidence.json")
        assert timing_row["plan"] == digest(root / OUT / "allocation-components.json")
        assert timing_row["files"] == digest(labels / "timing.csv")
        assert all(digest(labels / k / "validated.json") == v for k, v in timing_row["received"].items())
        evaluation = read(labels / "analysis.json")
        assert evaluation["source"] == digest(root / STUDY / "allocation_audit.py")
        assert all(digest(labels / k) == v for k, v in evaluation["files"].items())
        compare_rule = root / OUT / "allocation-components-follow.json"
        assert all(digest(root / k) == v for k, v in read(compare_rule)["sources"].items())
        lots = desk / "joint-orders/budget-matching"
        for close in range(1798372800, through + 1, 3600):
            m = lots / str(close)
            compare = read(m / "replay.json")
            assert compare["through"] == close and compare["hypothesis"] == digest(compare_rule)
            assert compare["policy"] == digest(lots / "weights.json") and compare["program"] == digest(
                root / STUDY / "budget_match_live.py"
            )
            assert all(digest(m / k) == v for k, v in compare["files"].items())
            assert compare["files"]["orders.csv"] == digest(lots / "1798372800/orders.csv")
    runtime = root / OUT / "iteration-speed"
    summary = read(runtime / "runs.json")
    assert summary["code"] == digest(root / STUDY / "study_timing.py") and summary["paths"] == 14640
    assert summary["account_hours"] == 127431360 and all(
        digest(runtime / k) == v for k, v in summary["summary"].items()
    )
    for value in runtime.glob("measured-*.json"):
        comparison = read(value)
        paired = root / OUT / "selective-short-review/performance" / value.stem[9:]
        assert comparison["equivalent"] and digest(paired / "verified.json") == comparison["reference"]
        assert digest(paired / "work.csv") == read(paired / "verified.json")["details"]
        assert all(digest(runtime / f) == v for f, v in comparison["files"].items())
    if (runtime / "benchmark.json").exists():
        result = read(runtime / "benchmark.json")
        assert result["same"] and result["program"] == digest(root / STUDY / "compare_workers.py")
        assert all(digest(runtime / k) == v for k, v in result["files"].items())
        for ticket, sha in result["records"].items():
            directory = root / OUT / "selective-short-review/performance" / ticket
            assert digest(directory / "verified.json") == sha
            proof = read(directory / "verified.json")
            assert digest(directory / "work.csv") == proof["details"]
            assert proof["paths"] == 2700 and proof["observations"] == 23483520 and proof["cases"] == 152295
            assert all(
                row["equal"] and not row["changed"] and row["error"] == 0 for row in proof["results"].values()
            )
    specific = root / OUT / "selective-short-review"
    if (specific / "checked.json").is_file():
        ready = read(specific / "checked.json")
        assert ready["plan"] == digest(root / OUT / "selective-short-review.json")
        assert ready["script"] == digest(root / STUDY / "selective_results.py")
        assert all(digest(specific / k / "manifest.json") == v for k, v in ready["records"].items())
        assert all(digest(specific / k) == v for k, v in ready["files"].items())
    else:
        assert through < 1798380000
    for timepoint in (1798369200, 1798380000):
        if through < timepoint:
            continue
        specific_folder = desk / "short-specific" / str(timepoint)
        data = read(specific_folder / "review.json")
        assert data["plan"] == digest(root / OUT / "selective-short-review.json")
        assert data["source"] == digest(root / STUDY / "selected_short.py")
        assert data["script"] == digest(root / STUDY / "short_target.py")
        assert all(digest(specific_folder / k) == h for k, h in data["tables"].items())
        assert all(digest(root / k) == h for k, h in data["inputs"].items())
    allocation = root / OUT / "allocation-timing"
    if (allocation / "result.json").is_file():
        explanation = read(allocation / "result.json")
        assert explanation["design"] == digest(root / OUT / "allocation-timing.json")
        assert explanation["program"] == digest(root / STUDY / "allocation_timing.py")
        assert len(explanation["receipts"]) == 12
        assert all(digest(allocation / k / "receipt.json") == v for k, v in explanation["receipts"].items())
        assert all(digest(allocation / k) == v for k, v in explanation["files"].items())
    else:
        assert through < 1798380000
    maturity = root / OUT / "late-signals"
    if (maturity / "review.json").is_file():
        verification = read(maturity / "review.json")
        assert verification["plan"] == digest(root / OUT / "late-signals.json")
        assert verification["script"] == digest(root / STUDY / "expiry_outcomes.py")
        assert all(digest(maturity / k / "registry.json") == v for k, v in verification["folders"].items())
        assert all(digest(maturity / f) == v for f, v in verification["tables"].items())
    else:
        assert through < 1798380000
    timing = root / OUT / "review-allocation"
    if (timing / "assessment.json").exists():
        quality = read(timing / "assessment.json")
        assert quality["plan"] == digest(root / OUT / "review-allocation.json")
        assert quality["program"] == digest(root / STUDY / "allocation_report.py")
        assert all(digest(timing / k / "verified.json") == v for k, v in quality["receipts"].items())
        assert all(digest(timing / f) == v for f, v in quality["files"].items())
    else:
        assert through < 1798380000
    casebook = root / OUT / "against-shorts.json"
    study = read(casebook)
    if through >= 1798365600:
        assert study["issued_ms"] < 1798365600 * 1000
        assert all(digest(root / k) == h for k, h in study["sources"].items())
    for close in (1798369200, 1798380000):
        if close <= through:
            note = read(desk / f"notes/contrary-{close}.json")
            assert note["code"] == digest(root / STUDY / "continuous_lesson.py")
            assert all(digest(root / k) == h for k, h in note["data"]["evidence"].items())
    volatility = root / OUT / "planned-volatility"
    if (volatility / "report.json").is_file():
        tests = read(volatility / "report.json")
        assert tests["study"] == digest(root / OUT / "planned-volatility.json")
        assert tests["program"] == digest(root / STUDY / "risk_comparison.py")
        assert len(tests["inputs"]) == 24 and all(
            digest(volatility / k / "verified.json") == v for k, v in tests["inputs"].items()
        )
        assert all(digest(volatility / name) == sha for name, sha in tests["files"].items())
    else:
        assert through < 1798380000
    winner = desk / "winner-reduction"
    if through >= 1798365600:
        proof = read(winner / "volume-condition.json")
        assert proof["code"] == digest(root / STUDY / "winner_flow.py")
        assert proof["issued"] < proof["target"] * 1000 and proof["concentration"] == digest(
            winner / "plans.json"
        )
        assert len(proof["profiles"]) == 19 and all(
            digest(root / file) == sha for file, sha in proof["inputs"].items()
        )
        assert all(
            row["decision"] == (3 if row["active"] and row["buy_minus_sell_share"] < 0 else 0)
            for row in proof["profiles"].values()
        )
    research = root / OUT / "winner-follow"
    if (research / "verified.json").is_file():
        findings = read(research / "verified.json")
        assert findings["design"] == digest(root / OUT / "winner-follow.json")
        assert len(findings["receipts"]) == 12 and all(
            digest(research / k / "receipt.json") == sha for k, sha in findings["receipts"].items()
        )
        assert all(digest(research / k) == sha for k, sha in findings["tables"].items())
    else:
        assert through < 1798380000
    data = root / OUT / "review-horizons"
    if (data / "verified.json").is_file():
        proof = read(data / "verified.json")
        assert proof["control"] == digest(root / OUT / "review-horizons.json")
        assert all(digest(data / f) == sha for f, sha in proof["files"].items())
        assert len(proof["sources"]) == 12 and all(
            digest(data / f / "index.json") == v for f, v in proof["sources"].items()
        )
    else:
        assert through < 1798380000


def inspect_actions(root, tag, through):
    inspect_continuous(root, through)
    desk = root / LIVE / "forward-desk"
    from experiment_rules import verify as verify_rules

    record = verify_rules(root)
    pinned = root / BASE / "settled" / "principle-snapshots" / tag
    assert verify_rules(pinned) == record
    assert digest(root / "principles.json") == digest(pinned / "principles.json")
    for stamp in range(1798358400, through + 1, 3600):
        hours = (stamp - 1798336800) // 3600
        for scope, signature, code in (
            ("time-scales", "verified.json", "decision_clock.py"),
            ("precedents", "evidence.json", "decision_precedents.py"),
        ):
            sample = desk / scope / str(stamp)
            result = read(sample / signature)
            assert result["code"] == digest(root / STUDY / code)
            assert result["through"] == stamp
            assert all(digest(root / file) == sha for file, sha in result["inputs"].items())
            assert all(digest(sample / file) == sha for file, sha in result["files"].items())
            if scope == "precedents":
                assert result["rows"] == 18 * hours and not result["replaced"]
                with (sample / "actions.csv").open(encoding="utf-8-sig") as inp:
                    data = list(csv.reader(inp))[1:]
                assert len(data) == 18 * hours and result["referenced"] == sum(int(x[3]) > 0 for x in data)
                assert sum(int(x[8]) for x in data) == result["changed"]
                assert all(int(x[10]) >= 0 and not int(x[26]) and float(x[27]) == 0 for x in data)
                for row in data:
                    if row[6] == row[7]:
                        assert row[8] == "0" and (not row[13] or abs(float(row[13])) < 1.0e-7)
            else:
                assert result["recorded"] == 18 * hours
        if stamp in (1798362000, 1798365600, 1798372800, 1798380000):
            sample = desk / "short-reaction" / str(stamp)
            result = read(sample / "audited.json")
            assert result["largest_error"] < 1.0e-9 and result["verifier"] == digest(
                root / STUDY / "compare_receipts.py"
            )
            assert result["comparisons"]["mac"] == digest(sample / "receipt.json")
            assert all(
                sha256(result["original"][k].encode()).hexdigest() == h
                for k, h in result["comparisons"].items()
            )
            assert result["until"] == stamp and result["source"] == digest(root / STUDY / "recovery_order.py")
            assert result["design"] == digest(root / OUT / "rising-breadth.json") and result[
                "initial"
            ] == digest(desk / "short-reaction/decision.json")
            assert all(digest(sample / file) == sha for file, sha in result["tables"].items())
            assert result["tables"]["orders.csv"] == digest(desk / "short-reaction/1798362000/orders.csv")
    for name, field in (("capacity-sharing", "files"), ("breadth-memory", "tables")):
        folder = root / OUT / name
        file = folder / "review.json"
        if not file.exists():
            assert tag != "d27-14"
            continue
        proof = read(file)
        assert all(digest(folder / k) == v for k, v in proof[field].items())
    prior = read(desk / "legacy-prices/confirmed.json")
    assert len(prior["inputs"]) == 8 and prior["code"] == digest(root / STUDY / "legacy_assessment.py")
    for name, source in prior["inputs"].items():
        assert digest(root / LIVE / "iterations" / ("original." + name + ".json")) == source["summary"]


def inspect(root, tag, through):
    inspect_actions(root, tag, through)
    rows, note_count = verify_directory(root, tag, through)
    live = root / LIVE
    accounts = root / ACCOUNTS
    entries = 0
    group_count = 0
    summaries = []
    for hour in range(3, int(tag[-2:]) + 1):
        k = f"d27-{hour:02}"
        seconds = 1798336800 + (hour - 2) * 3600
        old = live / "evidence" / k
        folder = live / "daily-audits"
        for n in (23 if hour == 12 else 24, hour - 2):
            table = standings(old, n)
            assert table["through"] == seconds and not table["missing"] and len(table["rows"]) == 24
            with (folder / f"{k}-{n}.csv").open(encoding="utf-8-sig") as f:
                recorded = {r[0]: r for r in list(csv.reader(f))[1:]}
            assert len(recorded) == 24
            for row in table["rows"]:
                for i, name in (
                    (4, "net"),
                    (5, "rate"),
                    (6, "drawdown"),
                    (7, "orders"),
                    (8, "fees"),
                    (9, "funding"),
                    (12, "combined"),
                ):
                    assert abs(float(recorded[row["group"]][i]) - row[name]) < 1.0e-6
                entries += 1
            summaries.append(
                [
                    k,
                    n,
                    table["positive"],
                    table["unique"],
                    table["rows"][0]["group"],
                    table["rows"][0]["rate"],
                ]
            )
        pair = folder / ("matched-" + k)
        bridge = read(pair / "source.json")
        assert bridge["through"] == seconds
        assert all(digest(root / file) == v for file, v in bridge["source"].items())
        assert all(digest(pair / file) == v for file, v in bridge["files"].items())
        path = folder / ("groups-" + k)
        data = read(path / "evidence.json")
        sources = dict(data["sources"])
        assert (
            data["start"] == 1798336800
            and data["end"] == seconds
            and sources.pop("new") == digest(accounts / f"audits/{seconds}.json")
        )
        assert len(sources) == 24 and all(digest(root / file) == v for file, v in sources.items())
        assert data["code"] == digest(
            root / STUDY / ("compare_groups.py" if hour <= 6 else "compare_recorded.py")
        ) and all(digest(path / f) == v for f, v in data["tables"].items())
        with (path / "totals.csv").open(encoding="utf-8-sig") as f:
            totals = list(csv.reader(f))[1:]
        assert len(totals) == 42
        for r in totals:
            if hour >= 7:
                assert len(r) == 20
                assert abs(float(r[19]) + sum(float(v) for v in r[8:11]) - float(r[11])) < 1.0e-6
                if int(r[18]):
                    assert not r[6] and not r[7] and r[0] == "原账户"
                else:
                    assert abs(float(r[6]) + float(r[7]) - float(r[19])) < 1.0e-6
            else:
                assert abs(sum(float(v) for v in r[6:11]) - float(r[11])) < 1.0e-6
            source = old if r[0] == "原账户" else accounts
            positions = read(source / r[1] / "paper.json")
            if hour >= 7:
                assert sum(
                    not a.get("book_sha256")
                    for a in positions["trades"]
                    if 1798336800 * 1000 <= a["ts"] < seconds * 1000
                ) == int(r[18])
            settled = [v for v in positions["hours"] if 1798336800 <= v["start"] < seconds]
            assert len(settled) == hour - 2 and not any(v["invalid"] for v in settled)
            net = math.fsum(math.fsum(v["pnl"].values()) for v in settled)
            assert abs(float(r[11]) - net) < 1.0e-6
            group_count += 1
    if through >= 1798358400:
        side = live / "forward-desk/side-pairs"
        lower = live / "forward-desk/initial-limits"
        bundles = read(lower / "tranches.json")
        initial = read(side / "portfolio-1798358400.json")
        assert bundles["terms"] == digest(root / OUT / "early-budget-live.json")
        assert bundles["base"] == digest(side / "portfolio-1798358400.json")
        assert initial["issued_ms"] <= bundles["issued_ms"] < 1798358400000
        for stamp in range(1798358400, through + 1, 3600):
            original = side / f"1798358400-{stamp}"
            account = lower / str(stamp)
            checked = read(account / "outcome.json")
            assert checked["reference"] == digest(original / "evidence.json")
            assert checked["proof"] == digest(lower / "tranches.json")
            assert checked["through"] == stamp and checked["start"] == 1798358400
            for folder, record in ((original, read(original / "evidence.json")), (account, checked)):
                assert all(digest(folder / k) == v for k, v in record["files"].items())
            with (original / "summary.csv").open(encoding="utf-8-sig") as a:
                old = list(csv.reader(a))[1:]
            with (account / "accounts.csv").open(encoding="utf-8-sig") as b:
                fresh = list(csv.reader(b))[1:]
            assert len(old) == 13 and len(fresh) == 6
            for i, j in ((2, 6), (5, 5)):
                for k in range(3, 15):
                    assert fresh[i][k] == old[j][k] or abs(float(fresh[i][k]) - float(old[j][k])) < 1.0e-6
            for sample in old + fresh:
                assert (
                    abs(float(sample[3]) - float(sample[7]) + math.fsum(float(x) for x in sample[8:12]))
                    < 1.0e-6
                )
            assert abs(float(fresh[0][3]) - float(fresh[4][3]) - checked["difference"]) < 1.0e-6
            assert checked["hours"] == (stamp - 1798358400) // 3600
            assets = live / f"funds/snapshots/{stamp}"
            report = read(assets / "summary.json")
            assert report["through"] == stamp and report["period"] == checked["hours"]
            assert len(report["history"]) == 36 and len(report["rows"]) == 6
            assert all(digest(assets / n) == v for n, v in report["files"].items())
            assert digest(assets / "simulation.csv") == checked["files"]["accounts.csv"]
            match = live / "forward-desk/joint-orders"
            bundle = match / str(stamp)
            verdict = read(bundle / "review.json")
            assert verdict["base"] == digest(account / "outcome.json") and verdict["prior"] == digest(
                match / "committed.json"
            )
            assert all(digest(bundle / f) == v for f, v in verdict["tables"].items())
            economic = verdict["effects"]
            assert abs(economic["change"] - economic["mark"] - math.fsum(economic["costs"])) < 1.0e-6
            if stamp in (1798358400, 1798362000, 1798369200, 1798380000):
                lead = lower / f"timing-{stamp}"
                checked_late = read(lead / "confirmed.json")
                assert checked_late["end"] == stamp and checked_late["plan"] == digest(
                    root / OUT / "small-book-delay.json"
                )
                assert all(digest(lead / n) == v for n, v in checked_late["output"].items())
        assert read(live / "funds/latest.json")["through"] == through
        if through == 1798380000:
            test = read(live / f"forward-desk/receipt-review/{through}.json")
            assert test["source"] == digest(root / STUDY / "saved_trades.py") and len(test["fixture"]) == 8
            assert all(r["same"] and r["filled"] == r["books"] for r in test["fixture"])
    return rows, note_count, entries, group_count, summaries


def make(tag):
    assert tag.startswith("d27-") and 6 <= int(tag[-2:]) <= 14
    origin, spec = check_sources()
    info = verify(ACCOUNTS)
    through = spec["start"] + (int(tag[-2:]) - 2) * 3600
    assert info["through"] == through
    from experiment_rules import verify as verify_rules

    version_dir = BASE / "settled" / "principle-snapshots"
    active = version_dir / tag
    policy = verify_rules(active)
    files = experiment_files(spec, tag, through)
    extended(files, tag)
    for path in [Path("experiment_rules.py"), Path("tests/test_experiment_rules.py")]:
        files[str(path)] = path
    for key in [*policy["files"], "principles.json"]:
        files[key] = active / key
    registry = {}
    for slot in [*(f"d27-{i:02}" for i in range(12, int(tag[-2:]) + 1)), "allocation-components-follow"]:
        stage = version_dir / slot
        document = verify_rules(stage)
        if slot == "allocation-components-follow":
            assert document["captured_ms"] <= read(OUT / "allocation-components-follow.json")["issued_ms"]
        if slot in ("d27-13", "d27-14"):
            assert document["captured_ms"] < (1798336800 + (int(slot[-2:]) - 2) * 3600) * 1000
        registry[slot] = document
        for key in [*document["files"], "principles.json"]:
            files[str(stage / key)] = stage / key

    contents = {k: digest(p) for k, p in sorted(files.items())}
    metadata = dict(
        principles=policy,
        rule_history=registry,
        trial=IDENTITY,
        experiment=EDITION,
        dashboard=read(RELEASE / "source.sha256.json")["sha256"],
        source=read(RELEASE / "source.sha256.json")["sha256"],
        base=read(origin / "source.sha256.json")["base"],
        paper=True,
        hours=info["hours"],
        start=utc(spec["start"]),
        through=utc(through),
        end=utc(spec["end"]),
        finished=info["finished"],
        checked=18,
        existing=24,
        details="含分时模拟、原始行情凭据、当时记录的决策、复算结果、历史摘要和代码补丁。大规模离线行情和逐条历史回放文件留在研究目录。",
        files=contents,
    )
    target = BASE / ("chainl-forward.zip" if info["finished"] else f"chainl-forward-{tag}.zip")
    temp = target.with_suffix(".pending")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for n, f in sorted(files.items()):
            z.write(f, n)
        z.writestr(
            "verification.json", json.dumps(metadata, allow_nan=False, ensure_ascii=False, sort_keys=True)
        )
    with TemporaryDirectory() as location, ZipFile(temp) as z:
        assert (
            z.testzip() is None
            and len(z.infolist()) == len(contents) + 1
            and json.loads(z.read("verification.json")) == metadata
        )
        assert all(sha256(z.read(k)).hexdigest() == v for k, v in contents.items())
        z.extractall(location)
        rows, notes, checked, groups, summaries = inspect(Path(location), tag, through)
    if target.exists():
        assert digest(target) == digest(temp)
    temp.replace(target)
    print("核算", rows, notes, checked, groups, summaries[-2:])
    print(target, len(contents), target.stat().st_size, digest(target))


if __name__ == "__main__":
    make(sys.argv[1])
