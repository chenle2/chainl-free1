from pathlib import Path
from tempfile import TemporaryDirectory
from sim.regime_observation import current
from sim.basket import timestamp
from sim.group_ledger import commit
from fresh_trial import make_models, save, cohorts, initialize, build, read, frozen, paper
from forward_cases import plan_for, cases, names, LOC, SOURCE, evaluate, revision
from collections import Counter


def test_case():
    state = LOC
    end = timestamp("2026-12-27T01:00:00Z")
    roster = make_models(state)
    test = end - 7200
    with TemporaryDirectory() as area:
        base = Path(area)
        root = base / "ledger"
        save(base / "spec", roster)
        actual, bounds = cohorts(base / "spec", list(roster), test, end)
        spec = dict(bounds, forecast_start=test - 24 * 86400, delay=5, lead=480, timeout=90)
        initialize(root, base / "spec", spec)
        proposed = {}
        for t in (test, test + 3600, end):
            src = state / "synchronized/events" / str(t)
            market = read(src / "market.json")
            order = charges = None
            if t < end:
                old = read(src / "decision.json")
                charges = read(src / "funding.json")
                positions, info = build(state, spec, roster, t, test, root)
                order = dict(old, targets=positions, mode="historical-integration")
                frozen(root / "events" / str(t) / "decision.json", order)
                view = current(state, t, spec["symbols"], SOURCE / str(t), 504)
                before = t * 1000 - 30000
                registry, _ = cases(spec, before)
                prior = names(view, t, before)
                print("已有案例", len(prior))
                request = dict(boundary=t, universes={"liquid": view})
                plans = {}
                for name, digest in spec["versions"].items():
                    uid = "forward." + name
                    folder = root / name
                    acct = (
                        read(folder / "paper.json")
                        if t > test
                        else paper.new_account(actual[name], digest, t)
                    )
                    assert acct["next"] == t
                    plans[uid] = plan_for(uid, folder, acct, actual[name], request, registry, before, True, 6)
                proposed[t] = dict(boundary=t, issued_ms=before, mode="历史重演", plans=plans)
            else:
                market = dict(market, entries={})
            commit(root, spec, actual, order, market, charges)
        rows, breakdown, records = evaluate(root, spec, end, proposed, {})
        revised = [revision(c, None, end * 1000 + 1) for c in records]
        assert len(rows) == len(revised) == 36
        print(len(rows), len(breakdown), Counter(x[-1] for x in rows))


if __name__ == "__main__":
    test_case()
