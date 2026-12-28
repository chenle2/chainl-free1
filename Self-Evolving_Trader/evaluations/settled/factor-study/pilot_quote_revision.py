from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.synchronized import wait_for
from pressure_audit import HOME
from pilot_arrival_quotes import data, ROOT as ARRIVAL
from pilot_public_book import client, depth, stamp
from pilot_signal_freeze import review
from pilot_confirm_ticket import price_order
from pilot_order_policy import number

PLAN = HOME / "second-quote-129.json"
KEY = "18ab0b36a928f4051ef0cc171f48cc0366f3d724d247e010510ab64d82509418"
SPEC = read(PLAN)["design"]
DEST = Path("evaluations/live/recheck-quotes")
RETRY = ("限价范围未覆盖全部委托", "限价范围内可见数量低于五倍")


def source(at):
    assert at in SPEC["时点"] and digest(PLAN) == KEY
    assert all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    plan, signature = review(at - 900, False)
    assert plan["action"] == at and plan["paper"]
    return dict(plan=KEY, intent=signature, at=at, source=digest(Path(__file__)), paper=True)


def book_rows(sample, after, cut):
    books = {}
    for r in sample:
        assert after <= r["opened"] <= r["received"] <= cut and r["venue"] == "perp"
        if not r["timely"] or r["event"] < after or int(r["event"]) > cut + 250:
            continue
        if cut - min(int(r["event"]), r["opened"]) > SPEC["时效"]:
            continue
        assert r["event"] == r["book"]["E"]
        books[r["symbol"]] = r
    return books


def changed(at, checked):
    published, proof = data(at)
    original = published["result"]["fresh"][0]
    assert original["scale"] == 1 and not original["blocked"]
    file = ARRIVAL / str(at) / "500.json"
    captured = read(file)
    assert captured["reference"] == proof["file"] and captured["delay"] == 500
    assert proof["published"] + 500 <= captured["opened"] <= captured["received"] <= checked
    books = book_rows(captured["rows"], proof["published"], checked)
    omitted = {n: v for n, v in original["skipped"] if v in RETRY}
    prior = {r["symbol"]: r for r in original["orders"]}
    chosen = []
    reasons = []
    for ideal in published["result"]["targets"]:
        name = ideal["symbol"]
        if name not in prior and name not in omitted:
            continue
        if name not in books:
            reasons.append([name, "缺少新盘口"])
            continue
        new, failed = price_order(ideal, books[name], 0.06)
        if failed:
            reasons.append([name, failed])
            continue
        assert number(new["qty"]) == number(ideal["qty"]) and new["limit"] == ideal["limit"]
        chosen.append(new)
    assert len(chosen) <= 2 and sum(number(v["notional"]) for v in chosen) <= 12
    assert sum(number(v["loss_at_stop"]) for v in chosen) <= number(SPEC["最大风险"])
    unchanged = [r for r in chosen if r["symbol"] in prior]
    return dict(
        original=original["orders"],
        late=unchanged,
        retry=chosen,
        eligible=sorted(omitted),
        rejected=reasons,
        hash=digest(file),
        published=proof["published"],
        observed=captured["received"],
        checked=checked,
    )


def take(at):
    pre = source(at)
    out = DEST / str(at)
    assert stamp() < at * 1000 and not (out / "before.json").exists()
    frozen(out / "before.json", dict(**pre, when=stamp()))
    wait_for(at)
    first = ARRIVAL / str(at) / "500.json"
    while not first.is_file():
        if stamp() >= (at + 60) * 1000:
            raise ValueError("原样本未取得，不补签")
        time.sleep(0.016)
    record = changed(at, stamp())
    output = out / "decision.json"
    frozen(output, dict(**record, registered=stamp(), prior=digest(out / "before.json")))
    since = stamp()
    assert since < (at + 60) * 1000
    names = sorted({t["symbol"] for k in ("original", "retry") for t in record[k]})
    wait_for((since + SPEC["延迟"]) / 1000.0)
    with client() as io, ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda name: depth(io, ("perp", name, at)), names))
    frozen(out / "books.json", dict(start=since, received=stamp(), decision=digest(output), rows=rows))


def verify(at):
    pre = source(at)
    out = DEST / str(at)
    before = read(out / "before.json")
    assert before.pop("when") < at * 1000 and before == pre
    decision = read(out / "decision.json")
    sample = read(out / "books.json")
    assert sample["decision"] == digest(out / "decision.json")
    assert decision.pop("prior") == digest(out / "before.json")
    issued = decision.pop("registered")
    assert decision == changed(at, decision["checked"])
    assert decision["checked"] <= issued <= sample["start"] < (at + 60) * 1000
    assert all(r["opened"] >= sample["start"] + SPEC["延迟"] for r in sample["rows"])
    records = book_rows(sample["rows"], sample["start"], sample["received"])
    target = [r["symbol"] for r in decision["retry"]]
    print(
        "首次与复核",
        at,
        issued - at * 1000,
        sample["received"] - sample["start"],
        decision["eligible"],
        decision["rejected"],
        [r["symbol"] for r in decision["original"]],
        target,
        sorted(records),
    )
    return decision, records, sample


if __name__ == "__main__":
    at = int(sys.argv[1])
    take(at)
    verify(at)
