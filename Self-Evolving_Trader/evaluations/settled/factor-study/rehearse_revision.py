from pathlib import Path
from tempfile import TemporaryDirectory
from sim.regime_observation import current
from sim.basket import timestamp
from sim.group_ledger import commit, verify
from fresh_trial import make_models, save, cohorts, initialize, build, read, frozen, paper
from forward_cases import plan_for, cases, names, LOC, SOURCE, evaluate, revision, publish_cards, ledger
from collections import Counter
import json, math


def demonstrate():
    state = LOC
    test = timestamp("2026-12-26T18:00:00Z")
    end = test + 7 * 3600
    full = make_models(state)
    roster = {
        k: v
        for k, v in full.items()
        if k
        in (
            "equal-long",
            "equal-short",
            "rate-short",
            "ridge-short",
            "growth-short",
            "cycle-momentum",
            "rate",
        )
    }
    assert len(roster) == 7
    with TemporaryDirectory() as area:
        base = Path(area)
        root = base / "journal"
        save(base / "source", roster)
        models, spec = cohorts(base / "source", list(roster), test, end)
        proof = read(state / "synchronized/trial.json")
        spec.update({k: proof[k] for k in ["delay", "lead", "timeout"]})
        initialize(root, base / "source", spec)
        entries = {}
        old = {}
        for t in range(test, end + 1, 3600):
            day = state / "synchronized/events" / str(t)
            market = read(day / "market.json")
            if t == end:
                market = dict(market, entries={})
                order = charges = None
            else:
                prior = read(day / "decision.json")
                order = dict(prior, targets={k: prior["targets"][k] for k in models})
                frozen(root / "events" / str(t) / "decision.json", order)
                charges = read(day / "funding.json")
                actual = read(Path("evaluations/live/regimes") / f"{t}.json")
                request = dict(boundary=t, universes=actual["universes"])
                timestamp_ms = t * 1000 - 500
                library, _ = cases(spec, timestamp_ms)
                result = {}
                for name, model in models.items():
                    folder = root / name
                    acct = (
                        read(folder / "paper.json")
                        if t > test
                        else paper.new_account(model, spec["versions"][name], t)
                    )
                    uid = "forward." + name
                    result[uid] = plan_for(uid, folder, acct, model, request, library, timestamp_ms, True, 6)
                entries[t] = dict(boundary=t, issued_ms=timestamp_ms, mode="历史重演", plans=result)
            commit(root, spec, models, order, market, charges)
            status = verify(root)
            if t == test:
                continue
            rows, parts, facts = evaluate(root, spec, t, entries, old)
            updated = [revision(r, old.get(r["card_id"]), t * 1000 + 500) for r in facts]
            publish_cards(base / "library", updated, t, t * 1000 + 500)
            old = {item["card_id"]: item for group in ledger(base / "library").values() for item in group}
            assert len(old) == status["hours"] * len(roster)
            print(
                status["hours"],
                len(rows),
                sum(r["meta"]["version"] > 1 for r in updated),
                Counter(r["status"] for r in updated),
            )
        assert (
            len(old) == 49
            and sum(r["meta"]["end_time"] >= r["meta"]["decision_time"] + 21600 for r in old.values()) == 14
        )


if __name__ == "__main__":
    demonstrate()
