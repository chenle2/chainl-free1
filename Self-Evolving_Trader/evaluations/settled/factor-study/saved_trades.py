from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import math
import sys
from sim import paper
from sim.attribution import compare
from sim.reconcile import recompute
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from microstructure.watch import atomic_json
from capital_control import BOOK, TRIAL

BASE = BOOK.parent / "forward-desk/receipt-review"


def check(uid, weighted, stop, spec, prices):
    with TemporaryDirectory() as d:
        temp = Path(d)
        folder = temp / uid
        folder.mkdir()
        depth = temp / "depth"
        depth.mkdir()
        names = spec["symbols"]
        scenario = read(BOOK / "regime-half/model.json")["scenario"]
        costs = scenario["costs"]
        model = dict(
            spec=dict(kind="ensemble", symbols=names),
            scenario=dict(notional=500.0, costs=costs),
            capital=10000.0,
        )
        atomic_json(temp / "quotes.json", dict(fixed=dict(perp=names)))
        atomic_json(folder / "model.json", model)
        path = folder / "paper.json"
        signed = digest(folder / "model.json")
        state = paper.new_account(model, signed, spec["start"])
        state["books_since"] = spec["start"]
        original = deepcopy(state)
        for t, (market, call, payment) in prices.items():
            atomic_json(depth / f"{t}.json", market["before"])
            for book in (state, original):
                paper.record_hour(book, t, market["quotes"], books=market["before"])
            if t == stop:
                break
            supplied = call["targets"][uid]
            allocation = (
                dict(
                    weights=supplied["weights"],
                    threshold=supplied["threshold"],
                    restore=False,
                    due=supplied["due"],
                )
                if weighted
                else None
            )
            targets = {s: (1 if w > 0.0 else -1 if w < 0.0 else 0) for s, w in supplied["weights"].items()}
            decision = dict(
                boundary=t,
                input_end=call["input_end"],
                issued=call["issued_ms"] // 1000,
                side=targets,
                allocation=allocation,
                by_weight=weighted,
            )
            for book in (state, original):
                book["forecasts"].append(decision)
                debit = paper.charge(book, payment["rows"])
                book["charges"].append(dict(time=t, amounts=debit))
                book["next"] = t + 3600
            if not supplied["due"]:
                continue
            for s in names:
                record = market["entries"][s]
                at = record["time"]
                book = record["book"]
                rules = record["rules"]
                args = book, rules, 500.0, costs, at
                pos = original["positions"][s]
                if weighted:
                    fill = paper.managed_fill(pos, s, allocation, *args)
                else:
                    fill = paper.apply_fill(pos, s, targets[s], *args, trim=False)
                if fill:
                    original["trades"].append(fill)
                paper.record_execution(path, state, decision, s, book, rules, at, allocation, False)
                if fill:
                    paper.record_execution(path, state, decision, s, book, rules, at, allocation, False)
                    assert len(state["trades"]) == len(original["trades"])
        assert state["positions"] == original["positions"] and state["hours"] == original["hours"]
        for a, b in zip(state["trades"], original["trades"], strict=True):
            assert {k: v for k, v in a.items() if k != "book_sha256"} == b
        atomic_json(path, state)
        result = recompute(temp, uid)
        assert result["checked_books"] == result["fills"] > 0 and not result["invalid"]
        rows, _ = compare(temp, [uid], spec["start"], stop)
        row = rows[0]
        assert row[5] == 0 and abs(row[12] - math.fsum(result["hourly_net"])) < 1.0e-6
        return dict(
            model=uid,
            weighted=weighted,
            positions=len(names),
            hours=result["completed"],
            filled=result["fills"],
            books=result["checked_books"],
            entries=[v["book_sha256"] for v in state["trades"]],
            same=state["positions"] == original["positions"],
        )


def run(stop):
    spec = read(BOOK / "trial.json")
    assert digest(BOOK / "trial.json") == TRIAL
    prices = {}
    evidence = {}
    for t in range(spec["start"], stop + 1, 3600):
        home = BOOK / f"events/{t}"
        files = ["market.json"] if t == stop else ["market.json", "decision.json", "funding.json"]
        prices[t] = tuple(
            read(home / k) if k in files else None for k in ("market.json", "decision.json", "funding.json")
        )
        for k in files:
            evidence[str(home / k)] = digest(home / k)
    cases = [
        check(k, b, stop, spec, prices)
        for k in ("regime-half", "relative-ratio-buffer", "ridge-short", "equal-long")
        for b in (False, True)
    ]
    BASE.mkdir(exist_ok=True)
    outputs = dict(
        trial=TRIAL,
        observed=stop,
        prior=evidence,
        fixture=cases,
        source=digest(Path(__file__)),
        usage="使用已观测盘口分别核对固定金额和权重下单的模拟成交、手续费、持仓、重复处理与逐小时账本。不会为原账户补写未留存的盘口。",
    )
    frozen(BASE / (str(stop) + ".json"), outputs)
    print(
        stop,
        len(cases),
        sum(x["filled"] for x in cases),
        sum(x["books"] for x in cases),
        digest(BASE / (str(stop) + ".json")),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
