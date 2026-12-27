from __future__ import annotations
import csv, math, shutil, time, json, sys
from pathlib import Path
from statistics import mean
from sim.cards import load_cards
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.basket import utc
from microstructure.watch import atomic_json

LIVE = Path("evaluations/live")
BASE = LIVE / "studies-next"
HOME = Path("knowledge/cards/market_reviews")
CYCLE = "震荡区间"
END = 1798336800
DATA = {
    "breadth": (1798326000, 3, "9dad0d80fe3eb9ca0d80a9a6588a75b3b5aae894305f906d02de5abdd9b0b584"),
    "interest": (1798329600, 2, "4cc0d8990bee85b1f638611932cf97752dfb61eedc643a15e1b5a298bbb859e3"),
}


def items(kind):
    t, h, signature = DATA[kind]
    label = "interest-flow" if kind == "interest" else "breadth"
    spec = BASE / f"{label}-{t}.json"
    data = read(spec)
    assert digest(spec) == signature and data["issued"] < t * 1000
    market = LIVE / f"regimes/{t}.json"
    assert digest(market) == data["market"]
    view = read(market)["universes"]["liquid"]
    assert view["asof"] == t - 3600 and view["regime"].startswith("震荡")
    evidence = {spec.name: signature, market.name: data["market"]}
    outcomes = []
    for n in (1, h):
        file = BASE / f"{kind}-review-{t}-{n}.json"
        r = read(file)
        assert r["prior"] == signature and r["start"] == t and r["end"] == t + n * 3600
        assert set(r["returns"]) == set(view["symbols"])
        for row in r["views"].values():
            assert math.isclose(row["pnl"], math.fsum(row["contracts"].values()), abs_tol=1.0e-7)
        evidence[file.name] = digest(file)
        outcomes.append(r)
    assert r["end"] == END
    return t, h, data, view, evidence, outcomes


def tranche(r):
    return int((r["end"] - r["start"]) // 3600)


def breadth_report(r):
    short = r["views"]["equal-short"]["pnl"]
    long = r["views"]["equal-long"]["pnl"]
    change = mean(r["returns"].values())
    assert math.isclose(change, r["average"], abs_tol=1.0e-11)
    assert (change < 0) == r["direction"] and (short <= 0) == r["side"]
    return f"{tranche(r)} 小时内，等权中间价变化 {change:+.3%}。新开等权空头净收益 {short:+.3f} USDT，新开等权多头 {long:+.3f} USDT，空仓为 0。"


def interest_report(p, r):
    follow = r["returns"][p["watch"]]
    benchmark = mean(r["returns"][s] for s in p["controls"])
    spread = follow - benchmark
    vals = r["views"]
    net = vals[p["priority"]]["pnl"]
    assert (
        math.isclose(spread, r["relative"], abs_tol=1.0e-11)
        and (spread < 0) == r["direction"]
        and (net > 0) == r["action"]
    )
    assert vals["空仓"]["pnl"] == 0.0
    return f"{tranche(r)} 小时内，1000PEPE 相对 HYPE、DOGE、BNB 的等权涨幅差为 {100 * spread:+.3f} 个百分点。首选对冲净收益 {net:+.3f} USDT，反向对冲 {vals['反向对冲']['pnl']:+.3f} USDT，只做空增仓组 {vals['做空增仓组']['pnl']:+.3f} USDT，只做空减仓组 {vals['做空减仓组']['pnl']:+.3f} USDT。"


def create(kind, issued):
    t, h, p, view, evidence, outcomes = items(kind)
    first, last = outcomes
    if kind == "breadth":
        priority = first
        result = "方向判断符合" if first["direction"] else "方向判断错误"
        result += "，等待优于开空或持平" if first["side"] else "，开空优于等待"
        name = "流动性组"
        case = "多数合约回落时是否从空仓开空"
        why = p["eligibility"] + "判定时 20 个合约中有 1 个近 24 小时上涨，18 个近 72 小时上涨。"
        action = p["views"]
        opposite = p["objection"]
        check = p["tests"]
        report = breadth_report(first) + breadth_report(last)
        lesson = "判断方向时先固定预测周期。决定是否新开仓时，另算双边价差、手续费、滑点及资金费。首小时方向预期和等待动作分别评分。"
        comparison = "在相同信号范围内，主评价采用下一小时，三小时另列。约束各币等额持仓，每个方案初始本金为 10,000 USDT。"
        limitation = "整点时已有仓位的决策还需核算继续持有的资金费和退出成本。等权市场中间价用于复核方向。"
        change = -first["views"]["equal-short"]["pnl"]
    else:
        priority = last
        result = "相对方向符合" if last["direction"] else "相对方向错误"
        result += "，对冲净收益为正" if last["action"] else "，对冲净收益非正"
        name = p["watch"]
        case = "卖压下区分持仓增加和持仓减少"
        terms = p["context"][name]
        why = f"1000PEPE 六小时主动量差 {terms[0]:+.2f}%，近 24 小时持仓量变化 {terms[1]:+.2f}%。相同卖压条件下，HYPE、DOGE、BNB 持仓量下降。"
        action = p["plan"]
        opposite = p["conditions"] + "若空头集中回补，原有相对价格变化可能反转。"
        check = p["test"]
        report = interest_report(p, first) + interest_report(p, last)
        lesson = "对冲方案应按两侧实际名义仓位估算预期收益，分别扣两侧开仓费用与可平仓成本。若相对价格优势过小，保留空仓。"
        comparison = "第一小时单列，第二小时为主评价。每一侧名义目标占本金 10%。触发条件来自六小时卖压和一天持仓量变化。"
        limitation = "同一时段的单边做空受整个市场涨跌影响。把单边和对冲收益分别记录，核对独立选币价值。"
        change = last["views"][p["priority"]]["pnl"]
    files = [k for k in evidence if "-review-" in k]
    return dict(
        card_id=f"{kind}-{t}",
        symbol=name,
        fmt=6,
        cycle=CYCLE,
        credit_R=None,
        category=case,
        reason=why,
        market_context=dict(
            source="binance-perp",
            interval="1h",
            trend=view["trend"],
            breadth=view["breadth"],
            pressure=view["flow"],
            regime=view["regime"],
        ),
        decision=dict(action=action, risk=opposite, description=check, invalidate=check),
        result=dict(
            R=None, outcome=result, gain=change, direction=priority["direction"], clock=tranche(priority)
        ),
        after=report,
        lesson=lesson,
        counterfactual=outcomes,
        falsification=check,
        transfer=comparison,
        counterexample=limitation,
        versions=[
            dict(
                at=p["issued"], reason="整点前登记风险、动作和失效条件", source=next(iter(evidence.values()))
            ),
            dict(at=issued, reason=result, source=[evidence[k] for k in files]),
        ],
        meta=dict(
            version=2,
            source="事前记录与真实盘口模拟复核",
            episode=str(t),
            decision_time=t,
            real_time_start=t,
            data_until=t - 3600,
            end_time=END,
            available_ms=issued,
            live_eligible=False,
            evidence=evidence,
        ),
    )


def main():
    lock = BASE / "record-two-reviews.json"
    if not lock.exists():
        for k in DATA:
            items(k)
        frozen(
            lock,
            dict(
                when=time.time_ns() // 1000000,
                prior=digest(HOME / "cases.csv"),
                script=digest(Path(__file__)),
            ),
        )
    commit = read(lock)
    assert commit["script"] == digest(Path(__file__))
    sign = commit["prior"]
    past = HOME / "history" / sign
    if not (past / "index.json").exists():
        assert digest(HOME / "cases.csv") == sign
        past.mkdir(exist_ok=True, parents=True)
        for path in [HOME / "cases.csv", *HOME.glob("*.jsonl"), HOME / "index.json"]:
            shutil.copyfile(path, past / path.name)
    initial = read(past / "index.json")
    if digest(HOME / "cases.csv") != sign:
        assert read(HOME / "index.json")["history"] == sign
    assert digest(past / "cases.csv") == sign and commit["when"] > max(END * 1000, initial["available_ms"])
    cards = load_cards(CYCLE, directory=past)
    with (past / "cases.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    versions = {}
    for kind in DATA:
        card = create(kind, commit["when"])
        assert card["card_id"] not in {r[0] for r in rows}
        cards.append(card)
        t = card["meta"]["decision_time"]
        parts = card["decision"]
        row = [
            card["card_id"],
            CYCLE,
            utc(t - 3600),
            utc(t),
            card["category"],
            card["reason"],
            parts["action"],
            parts["risk"],
            parts["description"],
            card["after"],
            card["lesson"],
            card["falsification"],
            card["meta"]["source"],
            card["transfer"],
            card["counterexample"],
            2,
        ]
        assert len(row) == len(rows[0])
        versions[kind] = card["meta"]["evidence"]
        rows.append(row)
        print(kind, card["result"], card["after"], flush=True)
    dest = HOME / (CYCLE + ".jsonl")
    part = dest.with_suffix(".partial")
    part.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in cards)
    )
    part.replace(dest)
    assert cards == load_cards(CYCLE, directory=HOME)
    write(HOME / "cases.csv", rows[0], rows[1:])
    atomic_json(
        HOME / "index.json",
        dict(
            initial,
            case_count=len(rows) - 1,
            version=initial["version"] + 1,
            history=sign,
            available_ms=commit["when"],
            paired_reviews=versions,
        ),
    )
    print(digest(HOME / "cases.csv"), digest(HOME / "index.json"), digest(dest))


if __name__ == "__main__":
    main()
