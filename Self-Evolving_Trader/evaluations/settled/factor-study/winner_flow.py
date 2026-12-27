from pathlib import Path
import sys
import time
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from gain_proposal import verify, TARGET, FILE, DIR
from family_report import ROOT

KEY = "14acb82384deade005004971da29104d93ec55f4a99233212907fc6e73147d41"
RULE = ROOT / "winner-follow.json"
OBS = ROOT.parents[1] / "observations" / str(TARGET)
OUTPUT = DIR / "volume-condition.json"


def evidence():
    plan = verify()
    record = read(OBS / "issued.json")
    receipt = read(OBS / "receipt.json")
    assert record["time"] == TARGET and record["issued_ms"] <= receipt["received"] < TARGET * 1000
    assert receipt["sha256"] == digest(OBS / "issued.json")
    assert all(digest(OBS / k) == v for k, v in record["sha256"].items())
    assert digest(RULE) == KEY and plan["issued"] <= read(RULE)["issued_ms"] < TARGET * 1000
    output = {}
    for uid, case in plan["books"].items():
        coin = case["leader"]
        price = read(OBS / (coin + ".json"))["klines"][-1]
        assert int(price[0]) == (TARGET - 7200) * 1000 and int(price[6]) + 1 == (TARGET - 3600) * 1000
        amount = float(price[5])
        bought = float(price[9])
        assert 0.0 <= bought <= amount and amount > 0
        sell = 2 * bought < amount
        output[uid] = dict(
            symbol=coin,
            active=case["eligible"],
            buy_minus_sell_share=2 * bought / amount - 1,
            decision=3 if case["eligible"] and sell else 0,
            comparison=4 if case["eligible"] and sell else 0,
        )
    refs = {str(p): digest(p) for p in (RULE, FILE, OBS / "issued.json", OBS / "receipt.json")}
    return dict(
        concentration=digest(FILE),
        history=KEY,
        inputs=refs,
        profiles=output,
        code=digest(Path(__file__)),
        target=TARGET,
    )


def verify_rule():
    draft = read(OUTPUT)
    snapshot = evidence()
    assert all(draft[k] == v for k, v in snapshot.items())
    assert read(OBS / "receipt.json")["received"] <= draft["issued"] < TARGET * 1000
    return draft


def create(mode):
    assert mode in ("write", "read")
    if mode == "write" and not OUTPUT.exists():
        data = evidence()
        when = time.time_ns() // 1000000
        assert when < TARGET * 1000
        frozen(OUTPUT, dict(**data, issued=when))
    draft = verify_rule()
    active = [a for a in draft["profiles"].values() if a["active"]]
    print(
        len(active),
        sum(v["decision"] > 0 for v in active),
        sorted(set((v["symbol"], v["buy_minus_sell_share"]) for v in active)),
        digest(OUTPUT),
    )


if __name__ == "__main__":
    create(sys.argv[1])
