from pathlib import Path
import csv
import time
import shutil
import json
from microstructure.watch import atomic_json
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.trader_view import label
from sim.live_table import write
from sim.basket import utc
from sim.cards import load_cards

FOLDER = Path("knowledge/cards/market_reviews")
BOOK = Path("evaluations/live/forward")
DESK = BOOK.parent / "forward-desk"
VERSION = "b8d95f5b04a9f71c2650347c4c0581b2a64654a15aba7e7a069280d0cf60a026"


def table(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def restore(target, source, when):
    prior = target / "history" / source
    if not (prior / "index.json").is_file():
        assert source == digest(target / "cases.csv")
        prior.mkdir(exist_ok=True, parents=True)
        for p in [target / "cases.csv", *target.glob("*.jsonl"), target / "index.json"]:
            shutil.copyfile(p, prior / p.name)
    snapshot = read(prior / "index.json")
    assert source == digest(prior / "cases.csv") and when > snapshot["available_ms"]
    return prior, snapshot


def archive(event, recipe, script):
    end = recipe["end"]
    record = DESK / "notes" / (event + ".json")
    assert digest(BOOK / "trial.json") == VERSION and read(BOOK / "status.json")["through"] >= end
    recipe["evidence"][str(BOOK / "trial.json")] = VERSION
    cards = recipe["items"]
    assert len({n["id"] for n in cards}) == len(cards)
    assert all(digest(Path(f)) == v for f, v in recipe["evidence"].items())
    if not record.exists():
        record.parent.mkdir(exist_ok=True, parents=True)
        frozen(
            record,
            dict(
                when=time.time_ns() // 1000000,
                prior=digest(FOLDER / "cases.csv"),
                code=digest(Path(script)),
                engine=digest(Path(__file__)),
                data=recipe,
            ),
        )
    obj = read(record)
    assert (
        obj["code"] == digest(Path(script))
        and obj["engine"] == digest(Path(__file__))
        and obj["data"] == recipe
    )
    stamp = obj["when"]
    assert stamp > end * 1000
    if digest(FOLDER / "cases.csv") != obj["prior"]:
        status = read(FOLDER / "index.json")
        if status.get("forward_events", {}).get(event) == digest(record):
            print("已归档", event, digest(record))
            return
        assert status["history"] == obj["prior"]
    prior, info = restore(FOLDER, obj["prior"], stamp)
    with (prior / "cases.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    by_name = {r[0]: i for i, r in enumerate(rows[1:], 1)}
    assert info["case_count"] == len(rows) - 1 == len(by_name)
    changes = {}
    for item in cards:
        at = item["begin"]
        plan = DESK / "plans" / f"{at}.json"
        assert recipe["evidence"][str(plan)] == digest(plan)
        settings = read(plan)
        assert settings["issued_ms"] < at * 1000 and settings["boundary"] == at and at < end
        view = settings["market"]
        cycle = label(view)
        if cycle not in changes:
            changes[cycle] = load_cards(cycle, directory=prior)
        updates = changes[cycle]
        uid = item["id"]
        old = next((r for r in updates if r["card_id"] == uid), None)
        if old:
            assert (
                old["meta"]["decision_time"] == at
                and old["meta"]["end_time"] < end
                and old["meta"]["available_ms"] < stamp
            )
            versions = list(old["versions"])
            old_evidence = old["meta"]["evidence"]
            assert all(digest(Path(k)) == v for k, v in old_evidence.items())
        else:
            assert uid not in by_name
            versions = [dict(at=item["issue"], reason=item["issuance"], source=item["issuance_sha"])]
            old_evidence = {}
        versions.append(dict(at=stamp, reason=item["revision"], source=digest(record)))
        outcome = dict(
            R=None,
            outcome=item["result"],
            gain=item["value"],
            clock=(end - at) // 3600,
            direction=item["judgement"],
        )
        meta = dict(
            version=len(versions),
            source=item["kind"],
            episode=str(at),
            decision_time=at,
            real_time_start=at,
            data_until=item["cut"],
            end_time=end,
            available_ms=stamp,
            live_eligible=False,
            evidence={**old_evidence, **recipe["evidence"], str(record): digest(record)},
        )
        card = dict(
            card_id=uid,
            symbol=item["asset"],
            fmt=6,
            cycle=cycle,
            credit_R=None,
            category=item["subject"],
            reason=item["reason"],
            market_context=dict(
                source="binance-perp",
                interval="1h",
                trend=view["trend"],
                breadth=view["breadth"],
                pressure=view["flow"],
                regime=view["regime"],
            ),
            decision=dict(
                action=item["action"], risk=item["risk"], description=item["check"], invalidate=item["check"]
            ),
            result=outcome,
            after=item["after"],
            lesson=item["lesson"],
            counterfactual=item["other"],
            falsification=item["check"],
            transfer=item["transfer"],
            counterexample=item["limit"],
            versions=versions,
            meta=meta,
        )
        row = [
            uid,
            cycle,
            utc(item["cut"]),
            utc(at),
            item["subject"],
            item["reason"],
            item["action"],
            item["risk"],
            item["check"],
            item["after"],
            item["lesson"],
            item["check"],
            item["kind"],
            item["transfer"],
            item["limit"],
            len(versions),
        ]
        assert len(row) == len(rows[0])
        if old:
            updates[updates.index(old)] = card
            rows[by_name[uid]] = row
        else:
            updates.append(card)
            rows.append(row)
    for cycle, updates in changes.items():
        file = FOLDER / (cycle + ".jsonl")
        tmp = file.with_suffix(".stage")
        tmp.write_text(
            "".join(
                json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in updates
            )
        )
        tmp.replace(file)
        assert updates == load_cards(cycle, directory=FOLDER)
    write(FOLDER / "cases.csv", rows[0], rows[1:])
    assert len(rows) - 1 == sum(len(load_cards(f.stem, directory=FOLDER)) for f in FOLDER.glob("*.jsonl"))
    events = {**info.get("forward_events", {}), event: digest(record)}
    atomic_json(
        FOLDER / "index.json",
        dict(
            info,
            available_ms=stamp,
            case_count=len(rows) - 1,
            version=info["version"] + 1,
            history=obj["prior"],
            forward_events=events,
        ),
    )
    print(len(rows) - 1, digest(FOLDER / "cases.csv"), digest(record))
    print([(c["id"], c["result"]) for c in cards])
