from __future__ import annotations

from .entry_memory import identifier
from .feedback import require


def check_legs(wallet, settled):
    expected = {o["symbol"]: o for o in wallet["trades"]}
    require(
        len(expected) == len(wallet["trades"]) and expected.keys() == settled["legs"].keys(), "持仓集合变化"
    )
    for name, leg in settled["legs"].items():
        order = expected[name]
        require(
            order == leg["entries"] and abs(sum(x["qty"] for x in leg["exits"]) - float(order["qty"])) < 1e-8,
            "原始成交或平仓数量有误",
        )
    for field in ("net", "gross", "fee", "funding"):
        require(
            abs(sum(v[field] for v in settled["legs"].values()) - settled[field]) < 1e-7, "持仓与账户有差异"
        )
    require(abs(settled["gross"] - settled["fee"] - settled["funding"] - settled["net"]) < 1e-7, "收益未核平")


def compare(wallets, grades, start, windows, max_delay):
    require(windows == [60, 180, 360] and len(grades) == 3 and "原版" in wallets, "持有窗口不完整")
    for minutes, grade in zip(windows, grades, strict=True):
        require(
            grade["start"] == start and grade["minutes"] == minutes and grade["paper"] is True, "模拟时点错位"
        )
        require(grade["accounts"].keys() == wallets.keys(), "工作账户变化")
        if grade["finish"] is not None:
            require(0 <= (grade["finish"] - (start + minutes * 60) * 1000) < max_delay, "报价超出约定窗口")
    end = grades[-1]["finish"]
    hours = (end - start * 1000) / 3600000 if end is not None else None
    rows = []
    seen = {}
    for label, wallet in wallets.items():
        key = identifier(sorted(wallet["trades"], key=lambda o: o["symbol"]))
        original = seen.setdefault(key, label)
        records = [x["accounts"][label] for x in grades]
        repeated = [x["accounts"][original] for x in grades]
        for record, ref in zip(records, repeated, strict=True):
            require(record["valid"] == ref["valid"], "相同持仓有效性有误")
            if record["valid"]:
                require(abs(record["net"] - ref["net"]) < 1e-8, "重复持仓损益不一致")
                check_legs(wallet, record)
        values = [r["net"] if r["valid"] else None for r in records]
        rates = [v / hours if v is not None and hours else None for v in values]
        changes = [v - values[0] if v is not None and values[0] is not None else None for v in values]
        reasons = [
            {s: [x["reason"] for x in leg["exits"]] for s, leg in r.get("legs", {}).items()} for r in records
        ]
        stopped = any(
            reason != "到期"
            for reasons_by_symbol in reasons
            for reasons_list in reasons_by_symbol.values()
            for reason in reasons_list
        )
        complete = all(v is not None for v in values) and hours is not None
        supporting = bool(
            complete and wallet["trades"] and not stopped and changes[-1] > 1e-9 and original == label
        )
        rows.append(
            {
                "account": label,
                "sameAs": None if label == original else original,
                "complete": complete,
                "net": values,
                "rate": rates,
                "change": changes,
                "reasons": reasons,
                "protect": stopped,
                "support": supporting,
            }
        )
    return {
        "paper": True,
        "hours": hours,
        "start": start,
        "end": end,
        "windows": windows,
        "rows": rows,
        "distinct": len(seen),
    }
