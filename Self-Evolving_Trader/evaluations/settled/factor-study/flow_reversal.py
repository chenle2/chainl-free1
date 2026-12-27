from __future__ import annotations
import csv
import math
from pathlib import Path
import time
from sim.basket import utc
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from capital_control import BOOK, TRIAL
from minute_table import OUT

OBS = OUT.parent.parent / "observations"
DESK = BOOK.parent / "forward-desk"
ROOT = DESK / "volume-turn"
EVENT = 1798354800
FILE = ROOT / "design.json"
TERMS = {
    "name": "六小时主动成交偏向卖方后，最近一小时价格和主动成交同时转强",
    "idea": "当缓慢信号仍要求持有空头，快速指标已大范围转向，继续按原仓位持有到下次调仓可能增加损失。只调整已具备同方向价格与成交量证据的合约，比较是否比单纯降低空头总额更有效。",
    "trigger": "20个合约最近一小时至少12个收涨，至少12个主动买量多于主动卖量。同时最近六小时至少12个主动卖量较大，收涨数量不超过8个。仅选六小时主动卖量占优，最近一小时价格上升且主动买量占优且已有空头持仓的合约。行情缺失时不触发。对照使用完全相同的逐小时行情。",
    "timing": "以已结束的一小时K线为单位。最后一根可用 K 线结束一小时后执行。15:00 北京时间在原计划不调仓的账户中记录一次，按同次实际模拟订单簿成交。下一次正常调仓时恢复原定决策。所有模拟账户均单列，未持有触发合约的作为不操作对照。",
    "primary": "以岭回归空头为主，比较将符合条件的空头数量减半与保持原仓、在所有空头间按市值同比例减仓三者。全平符合条件的空头作辅助比较。数量按步长向下取整，核对最小量、手续费、滑点、实际深度、资金费和预计平仓成本。若减仓后的差额低于交易所最小量，则本次不交易。",
    "tests": "一小时为主观察时段，在下一次调仓前结算。要求目标减半相对保持、同规模分散减仓均有正净增量，最大回撤不高于保持。分散减仓的名义金额偏离目标超过百分之一时标注不可直接相比。六小时复核时纳入全部后续原定调仓和偏移成本。其他账户为辅助，单次共享行情不重复计数。",
    "risk": "首次选择规则时已知此前的持仓表现与当前行情，属于探索。较小周期的反弹可能很快结束或横盘，空头减仓会损失随后的下跌收益。若后续主动成交再次偏向卖方，重新评估是否仍需减仓。此规则不改变正式模拟持仓。",
    "lead": "ridge-short",
    "n": 12,
    "limit": 8,
    "minimum": 20,
    "when": 1798354800,
    "observed": 1798353052156,
    "intervals": [1, 6],
    "grid": ["原方案", "指定空头减半", "等额分散减空", "平掉指定空头"],
}


def data(t):
    home = OBS / str(t)
    profile = read(BOOK / "trial.json")
    assert digest(BOOK / "trial.json") == TRIAL
    manifest = read(home / "issued.json")
    sealed = read(home / "receipt.json")
    assert manifest["time"] == t and manifest["issued_ms"] <= sealed["received"] < t * 1000
    assert sealed["sha256"] == digest(home / "issued.json") and all(
        digest(home / k) == v for k, v in manifest["sha256"].items()
    )
    with (home / "factors.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.reader(f))[1:]
    assert [r[2] for r in items] == profile["symbols"] and all(r[1] == utc(t - 3600) for r in items)
    fields = {}
    for row in items:
        s = row[2]
        entries = read(home / (s + ".json"))
        bars = entries["klines"][-7:]
        assert all(0 < float(r[5]) and 0 <= float(r[9]) <= float(r[5]) for r in bars)
        assert [int(r[0]) for r in bars] == [x * 1000 for x in range(t - 8 * 3600, t - 3600, 3600)]
        assert all(int(r[6]) == int(r[0]) + 3599999 for r in bars)

        def move(n):
            return float(bars[-1][4]) / float(bars[-1 - n][4]) - 1

        def ratio(n):
            return (
                2 * math.fsum(float(b[9]) for b in bars[-n:]) / math.fsum(float(b[5]) for b in bars[-n:]) - 1
            )

        assert abs(100 * ratio(6) - float(row[5])) < 1.0e-6
        assert abs(100 * move(6) - float(row[11])) < 1.0e-6
        fields[s] = dict(recent=move(1), earlier=move(6), flow_now=ratio(1), flow_slow=ratio(6))
    return fields, dict(
        issued=sealed["sha256"], stamp=sealed["received"], proof=digest(home / "receipt.json")
    )


def signal(fields):
    x = TERMS
    assert len(fields) == x["minimum"]
    gain = sum(v["recent"] > 0 for v in fields.values())
    bought = sum(v["flow_now"] > 0 for v in fields.values())
    previous = sum(v["earlier"] > 0 for v in fields.values())
    sold = sum(v["flow_slow"] < 0 for v in fields.values())
    hit = min(gain, bought, sold) >= x["n"] and previous <= x["limit"]
    selected = [
        s for s, v in fields.items() if hit and v["recent"] > 0 and v["flow_now"] > 0 and v["flow_slow"] < 0
    ]
    return dict(rising=gain, buy=bought, previous_rise=previous, sell=sold, hit=hit, selected=selected)


def register():
    ROOT.mkdir(parents=True, exist_ok=True)
    fields, source = data(EVENT)
    trigger = signal(fields)
    last = BOOK / "audits" / f"{EVENT - 3600}.json"
    assert read(last)["status"] == digest(BOOK / "status.json")
    accounts = {}
    for f in sorted(BOOK.glob("*/paper.json")):
        state = read(f)
        assert state["next"] == EVENT and state["mark"]["time"] == EVENT - 3600
        held = {k: p["qty"] for k, p in state["positions"].items() if p["qty"] < 0}
        matches = [s for s in trigger["selected"] if s in held]
        accounts[f.parent.name] = dict(negative=held, selected=matches)
    assert len(accounts) == 18 and accounts[TERMS["lead"]]["selected"]
    files = [
        last,
        BOOK / "trial.json",
        Path("evaluations/settled/factor-study/flow_reversal.py"),
        BOOK.parent / f"indicative/{TERMS['observed']}/market.json",
    ]
    meta = dict(
        rules=TERMS,
        market=trigger,
        fields=fields,
        before=accounts,
        proof=source,
        sources={str(p): digest(p) for p in files},
    )
    if not FILE.exists():
        stamp = time.time_ns() // 1000000
        assert max(source["stamp"], TERMS["observed"]) < stamp < EVENT * 1000
        frozen(FILE, dict(registered=stamp, **meta))
    record = read(FILE)
    stamp = record.pop("registered")
    assert record == meta and max(source["stamp"], TERMS["observed"]) < stamp < EVENT * 1000
    print(digest(FILE), stamp, round(EVENT - stamp * 0.001, 3), trigger, flush=True)
    print(sum(len(v["selected"]) > 0 for v in accounts.values()), accounts[TERMS["lead"]]["selected"])


if __name__ == "__main__":
    register()
