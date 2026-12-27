from pathlib import Path
import sys, hashlib, json
from collections import defaultdict, Counter
from statistics import median
from sim.book_receipt import validate
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc, timestamp

ROOT = Path("evaluations/live")
OUT = ROOT / "studies-next"


def review(key):
    funds = {"original": ROOT / "evidence" / key, "aligned": ROOT / "aligned/evidence" / key}
    for n in ("adaptive", "staggered", "relative", "confirmation", "disparity", "participation"):
        funds[n] = ROOT / n
    stop = read(funds["aligned"] / "status.json")["through"]
    primary = {
        int(p.stem): read(p) for p in (funds["original"] / "depth").glob("*.json") if int(p.stem) <= stop
    }
    latest = {}
    records = []
    counts = Counter()
    seen = set()
    errors = []

    def book(data, t, s, stamp, role, kind):
        ident = hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
        tag = (s, ident)
        try:
            validate(dict(boundary=t, symbol=s, time=stamp, book=data), t, s, stamp)
        except (ValueError, KeyError, TypeError) as e:
            errors.append([role, kind, t, s, str(e)])
            return
        b = float(data["bids"][0][0])
        a = float(data["asks"][0][0])
        if kind == "估值" and not 0 < t * 1000 - stamp <= 30000:
            errors.append([role, kind, t, s, "估值时间不符"])
        if kind != "估值" and stamp < t * 1000:
            errors.append([role, kind, t, s, "交易盘口早于整点"])
        if kind == "估值" and role != "original":
            if s not in primary[t] or primary[t][s] != data:
                errors.append([role, kind, t, s, "共享估值盘口不符"])
            else:
                counts[role, "估值重合"] += 1
        if kind == "交易":
            ref = latest.setdefault((t, s), ident)
            if ref != ident:
                errors.append([role, kind, t, s, "对照组交易盘口不一致"])
            elif role != "aligned":
                counts[role, "交易重合"] += 1
        if tag not in seen:
            counts[role, "首次"] += 1
        seen.add(tag)
        records.append(
            [
                utc(t),
                role,
                kind,
                s,
                stamp,
                int(data["E"]),
                stamp - int(data["E"]),
                stamp - t * 1000,
                b,
                a,
                20000 * (a - b) / (a + b),
                len(data["bids"]),
                len(data["asks"]),
                ident,
            ]
        )
        counts[role, kind] += 1

    for t, v in sorted(primary.items()):
        for s, d in sorted(v.items()):
            book(d, t, s, int(d["received"]), "original", "估值")
    for role, path in funds.items():
        if role != "original":
            for f in sorted((path / "events").glob("*/market.json")):
                event = read(f)
                t = event["boundary"]
                if t > stop:
                    continue
                for s, d in sorted(event["before"].items()):
                    book(d, t, s, d["received"], role, "估值")
                for s, d in sorted(event["entries"].items()):
                    book(d["book"], t, s, d["time"], role, "交易")
        for f in sorted(path.glob("*/books/*/*.json")):
            d = read(f)
            t = int(f.parent.name)
            if t > stop:
                continue
            assert d["boundary"] == t and d["symbol"] == f.stem
            book(d["book"], t, d["symbol"], d["time"], role, "成交存档")
    for file in sorted((ROOT / "post-depth").glob("*.json")):
        v = read(file)
        if v["boundary"] > stop:
            continue
        for s, d in v["entries"].items():
            book(d["book"], v["boundary"], s, d["time"], "independent", "独立取样")
    print(stop, len(primary), len(records), len(seen), len(errors), errors[:3])
    print(
        "原组合",
        Counter(map(len, primary.values())),
        "共享估值",
        sum(v for (r, k), v in counts.items() if k == "估值重合"),
        "共享交易",
        sum(v for (r, k), v in counts.items() if k == "交易重合"),
    )
    print(Counter(x[-1] for x in errors).most_common(6))
    if errors:
        return errors
    output = OUT / f"book-check-{stop}.csv"
    write_csv(
        output,
        [
            "边界",
            "来源",
            "用途",
            "合约",
            "接收毫秒",
            "行情毫秒",
            "到达时差毫秒",
            "相对整点毫秒",
            "买一",
            "卖一",
            "价差基点",
            "买侧档位",
            "卖侧档位",
            "内容摘要",
        ],
        records,
    )
    hint = {r: {k: v for (x, k), v in counts.items() if x == r} for r in sorted({r for r, k in counts})}
    frozen(
        output.with_suffix(".json"),
        dict(
            stop=stop,
            through=utc(stop),
            start=utc(min(primary)),
            market=digest(output),
            references=len(records),
            distinct=len(seen),
            details=hint,
            issues=0,
            depth={str(t): len(z) for t, z in sorted(primary.items())},
        ),
    )
    return []


if __name__ == "__main__":
    review(sys.argv[1])
