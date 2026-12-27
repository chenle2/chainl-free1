from __future__ import annotations
import math
import sys
import json
from hashlib import sha256
from pathlib import Path
from sim.attribution import account, midpoint
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.paper import closing_books

LIVE = Path("evaluations/live")
FRESH = LIVE / "forward"


def components(ledger):
    out = [
        ledger.price_pnl + ledger.spread,
        -ledger.spread,
        -ledger.fee,
        -ledger.funding,
        -ledger.reserve,
        ledger.net,
    ]
    assert math.isclose(ledger.price_pnl + math.fsum(out[2:-1]), out[-1], abs_tol=1.0e-6)
    if ledger.missing:
        out[:2] = [None, None]
    return out


def inspect(tag, stop):
    left = read(FRESH / "trial.json")["start"]
    hours = (stop - left) // 3600
    assert 1 <= hours <= 12 and left + 3600 * hours == stop and tag == "d27-" + utc(stop)[11:13]
    dest = LIVE / "daily-audits" / ("groups-" + tag)
    dest.mkdir(parents=True, exist_ok=True)
    sheets = []
    assets = []
    totals = []
    signatures = {}
    for label, folder, n in (("原账户", LIVE / "evidence" / tag, 24), ("同一起点", FRESH, 18)):
        paths = sorted(folder.glob("*/paper.json"))
        assert len(paths) == n
        beginning = closing_books(folder, left)
        ending = closing_books(folder, stop)
        for path in paths:
            uid = path.parent.name
            state = read(path)
            assert state["model"] == digest(path.parent / "model.json")
            if folder != FRESH:
                signatures[str(path)] = digest(path)
            else:
                signatures["new"] = digest(FRESH / f"audits/{stop}.json")
            parts, total = account(path.parent, state, left, stop, beginning, ending)
            opened = {s: 0.0 for s in state["positions"]}
            executions = []
            for order in state["trades"]:
                t = order["ts"]
                symbol = order["symbol"]
                if t < left * 1000:
                    opened[symbol] += order["quantity"]
                elif t < stop * 1000:
                    executions.append((symbol, int(t), round(order["quantity"], 10), order["price"]))
            history = [r for r in state["hours"] if left <= r["start"] < stop]
            assert len(history) == hours and not any(r["invalid"] for r in history)
            for row in history:
                sheets.append([label, uid, utc(row["end"]), math.fsum(row["pnl"].values())])
            numbers = components(total)
            if folder == FRESH:
                assert total.missing == 0
            assert abs(math.fsum(r[-1] for r in sheets[-hours:]) - total.net) < 1.0e-6
            fingerprint = sha256(
                json.dumps(
                    [
                        sorted((s, round(q, 9)) for s, q in opened.items() if abs(q) > 1.0e-9),
                        sorted(executions),
                    ],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            sizes = {s: q * midpoint(beginning[s]) if abs(q) > 1.0e-9 else 0.0 for s, q in opened.items()}
            for s, v in parts.items():
                assets.append(
                    [label, uid, s, opened[s], sizes[s], v.count, *components(v), v.missing, v.price_pnl]
                )
            hits = {s: v.net for s, v in parts.items()}
            best = max(hits, key=hits.get)
            worst = min(hits, key=hits.get)
            totals.append(
                [
                    label,
                    uid,
                    hours,
                    total.count,
                    math.fsum(abs(x) for x in sizes.values()),
                    math.fsum(sizes.values()),
                    *numbers,
                    total.net / hours,
                    best,
                    hits[best],
                    worst,
                    hits[worst],
                    fingerprint,
                    total.missing,
                    total.price_pnl,
                ]
            )
    totals.sort(key=lambda row: -row[11])
    basic = "批次 模型"
    cols = "中间价损益 交易价差滑点影响 手续费影响 资金费影响 平仓准备影响 净收益"
    files = {}
    for name, fields, rows in (
        (
            "totals",
            f"{basic} 小时 成交笔数 期初持仓总额 期初持仓净额 {cols} 每小时净收益 最大贡献合约 最大贡献 最低贡献合约 最低贡献 持仓与成交摘要 缺少成交盘口笔数 计入成交价差后的行情损益",
            totals,
        ),
        (
            "contracts",
            f"{basic} 合约 期初数量 期初金额 成交笔数 {cols} 缺少成交盘口笔数 计入成交价差后的行情损益",
            assets,
        ),
        ("periods", f"{basic} 截至UTC 当小时净收益", sheets),
    ):
        f = dest / (name + ".csv")
        assert all(len(r) == len(fields.split()) for r in rows)
        write(f, fields.split(), rows)
        files[f.name] = digest(f)
    frozen(
        dest / "evidence.json",
        dict(start=left, end=stop, sources=signatures, code=digest(Path(__file__)), tables=files),
    )
    for name in ("原账户", "同一起点"):
        records = [r for r in totals if r[0] == name]
        print(
            name,
            "缺少成交盘口",
            sum(r[-2] for r in records),
            len(records),
            sum(r[11] > 0 for r in records),
            len(set(r[-3] for r in records)),
            [[r[1], round(r[11], 3), r[-3][:6]] for r in records[:5]],
        )


if __name__ == "__main__":
    inspect(sys.argv[1], int(sys.argv[2]))
