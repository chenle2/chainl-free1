from __future__ import annotations
import gzip
import time
from pathlib import Path
import sys
import re
import json
from hashlib import sha256
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_audit import HOME

PLAN = HOME / "feedback-ledger-130.json"
KEY = "a60c1dc86488ee04ed2d145a3e160a31672a5a8197d9637eee5c086c8b8bcb7a"
DEST = Path("evaluations/live/feedback")
SPEC = read(PLAN)["design"]
FIELDS = (
    "model",
    "first",
    "next",
    "capital",
    "hours",
    "trades",
    "forecasts",
    "charges",
    "invalid",
    "scenario",
)
ORDER_FIELDS = (
    "symbol",
    "ts",
    "quantity",
    "price",
    "fee",
    "target",
    "realized",
    "reduce_only",
    "book_sha256",
)
LEDGER_FIELDS = (
    "time",
    "kind",
    "slot",
    "name",
    "reason",
    "elapsed",
    "exception",
    "net",
    "fee",
    "duration",
    "trigger",
    "side",
    "quantity",
    "gross",
    "stop",
    "status",
    "price",
    "risk",
    "possible",
    "skipped",
    "equity",
    "positions",
    "funding",
    "pnl",
    "code",
    "active",
    "kindName",
    "targets",
)


def market_inputs(root):
    result = []
    for group, folder in [("single", root), ("aligned", root / "synchronized")]:
        for f in sorted(folder.glob("*/paper.json")):
            assert f.is_file() and not f.is_symlink()
            raw = f.read_bytes()
            values = json.loads(raw)
            info = {k: values[k] for k in FIELDS if k in values}
            info["trades"] = [{k: v[k] for k in ORDER_FIELDS if k in v} for v in values["trades"]]
            info["forecasts"] = [
                {k: v[k] for k in ("boundary", "issued", "input_end", "side", "lag", "allocation") if k in v}
                for v in values["forecasts"]
            ]
            assert re.fullmatch(r"[A-Za-z0-9_.-]+", f.parent.name)
            result.append(dict(group=group, name=f.parent.name, stamp=sha256(raw).hexdigest(), account=info))
    assert result and any(r["group"] == "aligned" for r in result)
    return result


def demo_records(folder):
    path = folder / "events.jsonl"
    if not path.exists():
        return []
    raw = path.read_bytes().splitlines(keepends=True)
    result = []
    for i, line in enumerate(raw):
        if i == len(raw) - 1 and not line.endswith(b"\n"):
            break
        item = json.loads(line)
        assert item["seq"] == i
        row = {k: item[k] for k in LEDGER_FIELDS if k in item}
        if row["kind"] == "发出":
            doc = item["parameters"]
            row["intent"] = {
                k: doc[k]
                for k in (
                    "symbol",
                    "side",
                    "type",
                    "price",
                    "quantity",
                    "timeInForce",
                    "workingType",
                    "triggerPrice",
                    "reduceOnly",
                    "marginType",
                    "leverage",
                )
                if k in doc
            }
        if row["kind"] == "已结算":
            row["fills"] = [
                {k: v[k] for k in ("side", "filled", "price", "quote", "fee", "pnl", "start", "end", "fills")}
                for v in item["fills"]
            ]
            row["purpose"] = (
                "信号"
                if any(
                    r.get("tag") == item["tag"] and r.get("slot") in (1798434900, 1798438500) for r in result
                )
                else "流程"
            )
        if row["kind"] == "入场意向":
            row["tag"] = item["tag"]
        result.append(row)
    for row in result:
        row.pop("tag", None)
    return result


def publish(root, folder, label):
    assert re.fullmatch(r"[a-z0-9-]{2,36}", label)
    assert digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items())
    area = DEST / label
    now = area / "collected.json"
    packed = area / "input.json.gz"
    if not now.exists():
        accounts = market_inputs(root)
        venue = demo_records(folder)
        body = json.dumps(
            dict(accounts=accounts, venue=venue),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        assert not any(
            pattern in body
            for pattern in (
                b"apiKey",
                b"CHAINL_DEMO",
                b"private_key",
                b"clientOrderId",
                b"signature=",
                b"accountAlias",
                b"PRIVATE KEY",
            )
        )
        area.mkdir(parents=True, exist_ok=True)
        with packed.open("xb") as sink:
            sink.write(gzip.compress(body, compresslevel=4, mtime=0))
        frozen(
            now,
            dict(
                plan=KEY,
                script=digest(Path(__file__)),
                issued=time.time_ns() // 1000000,
                sha256=digest(packed),
                accounts=len(accounts),
                venue=len(venue),
            ),
        )
    proof = read(now)
    assert proof["sha256"] == digest(packed)
    print("账本快照", proof["issued"], proof["accounts"], proof["venue"], packed.stat().st_size)


def restored(label):
    area = DEST / label
    proof = read(area / "collected.json")
    packed = area / "input.json.gz"
    assert (
        proof["plan"] == KEY == digest(PLAN)
        and proof["script"] == digest(Path(__file__))
        and proof["sha256"] == digest(packed)
    )
    values = json.loads(gzip.decompress(packed.read_bytes()))
    assert len(values["accounts"]) == proof["accounts"] and len(values["venue"]) == proof["venue"]
    return values, proof["issued"]


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path.home() / ".config/chainl-free/demo/pilot80", sys.argv[2])
