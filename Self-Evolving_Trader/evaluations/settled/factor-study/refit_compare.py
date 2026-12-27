from __future__ import annotations

from dataclasses import replace
import hashlib

from iteration_study import matched, path_for, STUDY, utc, month_edges, timestamp
from iteration_walk import checked, RULE
from sim.group_ledger import read
from sim.regime_evaluation import validate_folder
from sim.regime_replay import save_sample, load_sample
from sim.regime_report import report
from sim.rate_audit import write_csv
from microstructure.watch import atomic_json

FIXED = STUDY / "fixed-recheck"
ROLL = STUDY / "rolling-recheck"


def portion(bounds):
    a, b = bounds
    tag = utc(a)[:7]
    fitted = read(STUDY / "refit-legacy" / (tag + ".json"))
    assert fitted["start"] == a and b == fitted["end"] and timestamp(fitted["model"]["fit_end"]) <= a - 86400
    members = fitted["model"]["spec"]["members"]
    tables = []
    for trial in matched(a, b, True):
        prof = trial.profile
        original = checked(path_for(a) / (prof.key + ".npz"))
        prior = trial.alternatives()
        assert original.version == prior.version
        save_sample(FIXED / "blocks" / tag, prior)
        model = prof.model
        if "members" in model["spec"]:
            model = dict(model, spec=dict(model["spec"], members=members), fit_end=fitted["model"]["fit_end"])
        updated = replace(trial, profile=replace(prof, model=model))
        latest = updated.alternatives()
        save_sample(ROLL / "blocks" / tag, latest)
        for case, d in enumerate(("正常", "成本增加", "输入滞后")):
            for name, data in (("固定旧回放", original), ("固定新回放", prior), ("月初更新", latest)):
                v = data.stats[case, 0]
                tables.append([tag, prof.key, d, name, len(original.reference[case]), *v.tolist()])
        if a >= timestamp("2026-05-01"):
            for src, obj, entry in ((FIXED, trial, prior), (ROLL, updated, latest)):
                history = [
                    load_sample(f)
                    for f in sorted((src / "blocks").glob("*/" + prof.key + ".npz"))
                    if f.parent.name < tag
                ]
                assert len(history) == int(tag[-2:]) - 1
                validate_folder(src / "walk" / tag, obj, history, entry, RULE)
    print(tag, len(tables), flush=True)
    return tables


def run():
    calendar = month_edges(timestamp("2026-01-01"), timestamp("2026-12-25"))
    rows = []
    for bounds in calendar:
        rows += portion(bounds)
    versions = {x.profile.key: x.profile.version for x in matched(*calendar[-1], True)}
    write_csv(
        STUDY / "classification" / "refit-bridge.csv",
        [
            "月",
            "账户",
            "情景",
            "口径",
            "小时",
            "收益",
            "回撤",
            "费用",
            "资金费",
            "笔数",
            "总敞口",
            "耗尽时点",
            "压力估值",
            "负收益",
            "正收益",
        ],
        rows,
    )
    from dataclasses import asdict

    for name, folder in (("fixed", FIXED), ("monthly", ROLL)):
        stage = folder / "walk"
        atomic_json(
            stage / "definition.json",
            dict(signature=RULE.signature(), parameters=asdict(RULE), versions=versions),
        )
        lookup = {
            str(t.relative_to(stage)): hashlib.sha256(t.read_bytes()).hexdigest()
            for t in sorted(stage.glob("*/*.npz"))
        }
        assert len(lookup) == 64
        atomic_json(stage / "hashes.json", lookup)
        report(stage, folder / "summary", 5000, 805321)
        print(name, len(lookup), flush=True)


if __name__ == "__main__":
    run()
