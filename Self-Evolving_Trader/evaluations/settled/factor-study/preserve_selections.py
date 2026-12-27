from pathlib import Path
import json
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from hashlib import sha256

cards = Path("knowledge/cards/portfolio")
audit = Path("evaluations/live/case-audits")
events = Path("evaluations/settled/factor-study/case-inputs")
latest = read(cards / "index.json")
assert latest["through"] == 1798311600
for collection in sorted((cards / "collections").iterdir()):
    lines = sorted(
        [json.loads(k) for file in collection.glob("*.jsonl") for k in file.read_text().splitlines()],
        key=lambda x: (x["meta"]["decision_time"], x["card_id"]),
    )
    end = max(e["meta"]["first_end"] for e in lines)
    stamp = read(events / f"stamp-{end}.json")
    files = {}
    for name in dict.fromkeys(r["cycle"] for r in lines):
        file = collection / (name + ".jsonl")
        files[file.name] = digest(file)
    index = dict(
        collection="collections/" + collection.name,
        files=files,
        through=end,
        available_ms=stamp["generated_ms"],
        count=len(lines),
    )
    identity = sha256(json.dumps(index, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    proof = audit / f"{end + 3600}.json"
    expected = read(proof)["library"] if proof.exists() else digest(cards / "index.json")
    assert identity == expected
    if proof.exists():
        proposed = read(Path("evaluations/live/proposals") / f"{end + 3600}.json")
        control = {item["card_id"]: item for item in lines}
        for uid, item in proposed["plans"].items():
            assert all(
                control[prior["card_id"]]["meta"]["account"] == uid
                and prior["available_ms"] < proposed["started_ms"]
                for prior in item["prior"]
            )
    dest = cards / "history" / (identity + ".json")
    frozen(dest, index)
    assert digest(dest) == identity
    print(end, len(lines), identity[:12])
