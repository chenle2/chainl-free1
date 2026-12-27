from __future__ import annotations

import json
from pathlib import Path
import time
import math
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.live_table import write
from sim.cards import load_cards

ROOT = Path("evaluations/settled/factor-study/iteration/weekday")
STORE = Path("knowledge/cards/market_reviews")
ASSET = "EVAAUSDT"
BASE = "仅动量与资金费"
SHIFT = "持仓相对全体"
FILTER = "方向冲突停用"
HALF = "方向冲突停用且该合约减半"


def evaluate(source):
    raw = read(source / "information.json")
    stock = next(r for r in raw["attributes"] if r["symbol"] == ASSET)
    assert raw["until"] + 3600 == raw["clock"] and stock["trend"] * stock["fund"] < 0
    gained = stock["week"] > 0
    original = stock["old"]
    new = stock["new"]
    rising = stock["oi_day"] > 0
    situation = "极速上涨" if gained else "极速下跌"
    reason = f"此前七天收益率 {stock['week']:+.2%}，最近一天持仓量变化 {stock['oi_day']:+.2%}。十四天动量得分 {stock['trend']:+.3f}，资金费项 {stock['fund']:+.3f}，方向相反。"
    pressure = f"大户持仓多空比 {stock['big']:.3f}，全体账户多空比 {stock['individuals']:.3f}，二者之比 {stock['big'] / stock['individuals']:.3f}。引入该指标后，候选多头排名由第 {stock['rank_before']} 变为第 {stock['rank_after']}。"
    if gained and original == 0.0 and new > 0 and not rising:
        action = FILTER
        plan = "暂缓新开该合约，保留原有的单币风险上限，在动量与资金费判断相反的合约上停用多空比加分。"
        objection = "涨势可能延续。放弃开仓也会失去后续涨幅，持仓量下降也可能来自平仓。"
        revisit = "价格动量和资金费判断重新同向、持仓量与主动成交同时改善时再考虑纳入。"
        alternate = "两组目标权重等分"
        event = "高位新开仓"
        mechanism = "全体账户多空比很低，两个比值相除后放大了相对排名。新增的仓位使组合承担了随后的价格下跌。"
    elif not gained and original > 0.0 and new == 0.0 and rising:
        action = HALF
        plan = "先区分相对比值下降的来源。保留一半原目标仓位，给可能的反弹留出部分敞口，限制继续下跌的损失。"
        objection = "长期跌幅很大，持仓量增加既可能来自买方也可能来自卖方。减仓会降低突然反弹时的收益。"
        revisit = "继续创出新低且主动卖出占比上升时复核退出，动量由负转正时再评估恢复仓位。"
        alternate = FILTER
        event = "急跌后管理已有多头"
        mechanism = "全体账户多空比快速上升压低相对排名。按新排名退出原有多头会错过随后的反弹。"
    else:
        raise ValueError("经验卡的触发条件发生变化")
    return dict(
        time=raw["clock"],
        input_end=raw["until"],
        snapshot=stock,
        cycle=situation,
        group=event,
        reason=reason + pressure,
        action=action,
        plan=plan,
        objection=objection,
        revisit=revisit,
        alternate=alternate,
        mechanism=mechanism,
    )


def compare(folder, entry, registered):
    observed = read(folder / "observed.json")
    result = read(folder / "paired.json")
    cross = read(folder / "independent.json")
    assert cross["bars"] == 2880 and observed["start"] == entry["time"] == result["clock"]
    assert abs(cross["mark"] - cross["quote"]) < 0.5
    all_terms = {v["rule"]: v for v in result["results"] if v["span"] == 48}
    assert len(all_terms) == 7 and len({v["nav"] for v in all_terms.values()}) == 1
    no = all_terms[BASE]
    moved = all_terms[SHIFT]
    own = all_terms[entry["action"]]
    other = all_terms[entry["alternate"]]
    cash = all_terms["本轮不调仓"]
    description = (
        f"随后 48 小时，合约价格变化 {cross['quote']:+.2f}%，分钟标记价格变化 {cross['mark']:+.2f}%。"
        f"相同的期初净值 {no['nav']:.2f} USDT 和持仓下，原规则净收益 {no['net']:+.2f} USDT，直接加入持仓比为 {moved['net']:+.2f} USDT。"
        f"复盘方案净收益为 {own['net']:+.2f} USDT，相对直接采用持仓比 {own['net'] - moved['net']:+.2f} USDT，相对原策略 {own['net'] - no['net']:+.2f} USDT。"
        f"另一个方案“{entry['alternate']}”为 {other['net']:+.2f} USDT，本轮不调仓为 {cash['net']:+.2f} USDT。"
    )
    if entry["action"] == HALF:
        description += f"减半使组合窗口回撤由 {other['drawdown']:.2%} 降至 {own['drawdown']:.2%}，损失了 {other['net'] - own['net']:.2f} USDT 的收益。"
    refute = (
        "若在其他合约、其他时段控制市场方向和成本后，冲突时停用附加信息持续减少净收益，重新评估该筛选条件。"
    )
    return dict(
        card_id="event-" + str(entry["time"]),
        symbol=ASSET,
        fmt=6,
        cycle=entry["cycle"],
        category=entry["group"],
        reason=entry["reason"],
        credit_R=None,
        market_context=dict(source="binance-perp", interval="1h", **entry["snapshot"]),
        decision=dict(
            action=entry["action"],
            position=own["position"],
            description=entry["plan"],
            risk=entry["objection"],
            invalidate=entry["revisit"],
        ),
        after=description,
        result=dict(R=None, net=own["net"], outcome="历史重演"),
        counterfactual=all_terms,
        lesson=entry["mechanism"] + "分别观察分子、分母及同组分布，先核对原来的持仓，再决定是否调整。",
        falsification=refute,
        meta=dict(
            source="事后选取的历史案例",
            episode=str(entry["time"]),
            real_time_start=entry["time"],
            data_until=entry["input_end"],
            decision_time=entry["time"],
            end_time=observed["end"],
            available_ms=registered,
            live_eligible=False,
            evidence={f.name: digest(f) for f in sorted(folder.glob("*.json"))},
        ),
    )


def export():
    issued = ROOT / "case-published.json"
    if not issued.exists():
        frozen(issued, dict(time=time.time_ns() // 1000000))
    stamp = read(issued)["time"]
    cards = []
    for source in sorted((ROOT / "cases").glob("1*")):
        view = evaluate(source)
        card = compare(source, view, stamp)
        assert card["meta"]["available_ms"] > card["meta"]["end_time"] * 1000
        cards.append(card)
    assert len(cards) == 2
    a, b = [c["market_context"] for c in cards]
    large = math.log(b["big"] / a["big"])
    people = math.log(b["individuals"] / a["individuals"])
    effect = people / (people - large)
    STORE.mkdir(parents=True, exist_ok=True)
    frozen(
        STORE / "index.json",
        dict(
            available_ms=stamp,
            case_count=len(cards),
            denominator_share=effect,
            caveat="复盘规则由案例启发，两段行情仅用于解释，单独记录并与事前判断分开。",
        ),
    )
    rows = []
    for case in cards:
        name = case["cycle"]
        dest = STORE / (name + ".jsonl")
        payload = json.dumps(case, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        if dest.exists():
            assert dest.read_text(encoding="utf-8") == payload
        else:
            with dest.open("x", encoding="utf-8") as f:
                f.write(payload)
        assert load_cards(name, directory=STORE) == [case]
        meta = case["meta"]
        des = case["decision"]
        rows.append(
            [
                case["card_id"],
                name,
                utc(meta["data_until"]),
                utc(meta["decision_time"]),
                case["category"],
                case["reason"],
                des["description"],
                des["risk"],
                des["invalidate"],
                case["after"],
                case["lesson"],
                case["falsification"],
                meta["source"],
            ]
        )
    write(
        STORE / "cases.csv",
        [
            "卡片",
            "行情",
            "输入截至 UTC",
            "回放起点 UTC",
            "情景",
            "当时信息",
            "复盘动作",
            "反向证据和风险",
            "复核条件",
            "相同持仓和净值下的结果",
            "经验",
            "推翻条件",
            "来源",
        ],
        rows,
    )
    print(len(rows), effect, digest(STORE / "cases.csv"))


if __name__ == "__main__":
    export()
