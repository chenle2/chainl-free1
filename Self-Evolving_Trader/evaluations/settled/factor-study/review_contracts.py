from pathlib import Path
import json
from collections import Counter
from sim.trader_plans import relevant
from sim.trader_view import Situation, known_positions, checksum
from sim.risk_evidence import position_details, explain_risk, risk_context
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.basket import utc
import sys


def verify(live, original, aligned, from_t, through):
    registry = relevant(live, original, aligned)
    report = Counter()
    bysymbol = Counter()
    assert len(registry) == 82
    for t in range(from_t, through + 1, 3600):
        path = live / "proposals" / f"{t}.json"
        plan = read(path)
        market = read(live / "regimes" / f"{t}.json")
        proof = read(live / "case-audits" / f"{t}.json")
        snapshot = digest(path)
        assert plan["mode"] == "事前记录" and plan["source"] == checksum(market)
        assert plan["issued_ms"] <= proof["verified_ms"] < t * 1000 and proof["snapshot"] == snapshot
        assert set(plan["plans"]) == set(registry)
        out = {}
        for uid, proposal in plan["plans"].items():
            folder, state, model = registry[uid]
            s = Situation(**proposal["scene"])
            view = market["universes"][s.scope]
            holdings, n = known_positions(state["trades"], model["spec"]["symbols"], s.issued)
            assert n == s.prior_orders and s.uid == uid and s.model == state["model"]
            capital = model.get("capital", model["scenario"]["notional"] * len(view["symbols"]))
            risks = position_details(s, view, holdings, capital)
            origin = "据事前资料复算"
            if "contract_risks" in proposal:
                origin = "事前记录"
                assert risk_context(proposal)["contract_risks"] == risks
            report[origin] += 1
            if not risks:
                continue
            out[uid] = dict(
                source=origin, records=risks, detail=explain_risk(risks), action=proposal["choice"]
            )
            for r in risks:
                bysymbol[t, r["symbol"], r["flow_trigger"], r["funding_trigger"]] += 1
        dest = live / "studies-next" / f"exposure-{t}.json"
        frozen(dest, dict(time=t, plan=snapshot, market=plan["source"], risks=out))
        print(utc(t), len(out), digest(dest)[:12])
    print("records", report, len(bysymbol), sum(bysymbol.values()))
    for key, n in list(bysymbol.items())[-4:]:
        print(key, n)


if __name__ == "__main__":
    live = Path("evaluations/live")
    verify(live, Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
