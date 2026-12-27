from __future__ import annotations

from collections import defaultdict
import json
import math
import re
import time

from microstructure.watch import atomic_json
from .action_effect import separate
from .basket import utc
from .group_ledger import read, frozen
from .regime_observation import digest
from .risk_evidence import explain_risk, risk_context
from .trader_outcomes import HOUR, outcomes
from .trader_plans import ledger, relevant
from .trader_reentry import resumption
from .trader_recovery import follow_up
from .trader_view import ACTIONS, checksum


def rounded(x):
    if isinstance(x, dict):
        return {key: rounded(v) for key, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [rounded(v) for v in x]
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("经验卡出现非有限值")
        return round(x, 8)
    return x


def fmt(amount):
    return f"{amount:+.2f} USDT"


def question(plan):
    if plan["initial"] != "scheduled":
        return plan["initial"]
    if plan["scene"]["gross"] > 0.08:
        return "half"
    return "defer"


def evidence(test, case, span):
    reference = case["scheduled"]["net"]
    against = case.get(test)
    base = f"{span} 小时原策略 {fmt(reference)}。"
    if against is None:
        return base + "缺少动作所需的可成交盘口或持仓，该改动留待复核。"
    difference = against["delta"]
    result = f"{ACTIONS[test]}后 {fmt(against['net'])}，相对原计划 {fmt(difference)}。"
    return base + result


def summarize_case(card, key):
    options = card["counterfactual"]
    initial = options["options"]
    follow = options["six_hours"]
    restored = options["return_after_one"]
    test = initial.get(key)
    actual = card["decision"]["choice"]
    alternative = initial.get(actual)
    if alternative is None:
        return "缺少可执行的对照", None, "保留未完成的检验，下一次优先核对决策后对应的盘口和成交量。"
    if test is None:
        return "缺少可执行的对照", None, "本轮保留原计划。比较其他动作需要同一时间可用的持仓与执行数据。"
    score = test["delta"]
    if not follow:
        return "等待六小时复核", score, "先记录短期损益，等待完整观察期结束。"
    if key not in follow:
        return "缺少六小时对照", score, "保留首段判断，较长时段的估值或执行数据仍有缺口。"
    longer = follow[key]["delta"]
    temporary = restored.get(key, {}).get("delta")
    if score > 1.0e-6 and longer < -1.0e-6:
        return (
            "短期改善，持有期恶化",
            score,
            "若先降低风险，应同时检验恢复仓位的条件和成本。持续减仓可能错失行情反转后的收益。",
        )
    if score < -1.0e-6 and longer > 1.0e-6:
        return "短期恶化，持有期改善", score, "延长观察窗口改变了比较结果。重新检查减仓时点及原信号的有效期。"
    if temporary is not None and score > 1.0e-6 and temporary < -1.0e-6:
        return (
            "恢复成本抵消短期改善",
            score,
            "恢复原仓位后相对收益转负。下一轮需要提高动作触发门槛，并估算两次交易的总成本。",
        )
    if longer > 1.0e-6 and score > 1.0e-6:
        return "两个时段均改善", score, "保留候选改动，在其他独立市场时段继续验证。"
    if longer < -1.0e-6 and score < -1.0e-6:
        return "两个时段均恶化", score, "原计划在两个窗口均占优。记录可能失去的盈利机会，复查是否过早干预。"
    return "差异尚不稳定", score, "进一步检验信号强度、成交条件与实际持仓的关系。"


def make_card(uid, folder, aligned, live, state, model, rows, record, proposal, through, rates):
    stamp = record["start"]
    plan = proposal["plans"][uid]
    scene = plan["scene"]
    if (
        scene["model"] != state["model"]
        or scene["stamp"] != stamp
        or scene["uid"] != uid
        or proposal["boundary"] != stamp
    ):
        raise ValueError("观点与交易记录不一致")
    if proposal["mode"] == "事前记录" and proposal["issued_ms"] >= stamp * 1000:
        raise ValueError("事前判断晚于调仓时点")
    extra = live / "post-depth"
    span = (record["end"] - stamp) // HOUR
    options = outcomes(folder, aligned, extra, state, rows, plan, record["end"], rates)
    if not options or abs(options["scheduled"]["net"] - record["net"]) > 1.0e-6:
        raise ValueError("首段复算与实际净收益不同")
    end = stamp + 6 * HOUR
    longer = None
    replay = {}
    restored = {}
    if end <= through:
        longer = outcomes(folder, aligned, extra, state, rows, plan, end, rates)
        if longer and span == 1:
            replay = follow_up(folder, aligned, extra, state, model, rows, plan, options, longer, end)
    if span == 1 and stamp + 2 * HOUR <= through:
        restored = resumption(folder, aligned, extra, state, rows, plan, rates, options)
    test = question(plan)
    side = "多头" if scene["net"] > 0.15 else "空头" if scene["net"] < -0.15 else "双向或空仓"
    sample = scene["scope"]
    key = f"{uid}-{stamp}"
    until = end if longer else record["end"]
    context = {
        k: scene[k]
        for k in (
            "trend",
            "impulse",
            "breadth",
            "net",
            "gross",
            "ratio",
            "pressure",
            "regime",
            "largest",
            "held",
            "relative",
            "imbalance",
            "interest",
            "premium",
            "external",
            "funding_cost",
        )
    }
    context.update(risk_context(plan))
    card = dict(
        card_id=key,
        cycle=scene["cycle"],
        fmt=6,
        symbol="流动性组" if sample == "liquid" else "币价组",
        category=plan["category"],
        reason=plan["reason"] + explain_risk(context.get("contract_risks", [])),
        objection=plan["objection"],
        invalidate=plan["invalidate"],
        market_context=dict(source="binance-perp", interval="1h", scope=sample, **context),
        cost_bps=state["scenario"]["costs"],
        credit_R=None,
        decision=dict(
            action=plan["rule"],
            side=side,
            choice=plan["choice"],
            initial=plan["initial"],
            references=plan["references"],
            revision=plan["revision"],
            challenger=test,
            vulnerable=scene["vulnerable"],
        ),
        result=dict(
            outcome="亏损" if record["net"] < -1.0e-9 else "盈利" if record["net"] > 1.0e-9 else "持平",
            R=None,
            net=record["net"],
            driver=record["driver_text"],
            action=record["action"],
            worst=record["worst"],
            worst_net=record["worst_net"],
            execution_offset=record["fill_offset"],
            configured=record["configured_delay"],
            book_age=record["book_age"],
            accounting=record["parts"],
        ),
        counterfactual=dict(
            options=options, six_hours=longer, return_after_one=replay, exact_reentry=restored
        ),
        meta=dict(
            account=uid,
            model=state["model"],
            source=proposal["mode"],
            episode=key,
            first_end=record["end"],
            real_time_start=stamp,
            decision_time=stamp,
            signal_time=scene["issued"],
            issued_ms=proposal.get("issued_ms"),
            data_until=scene["cutoff"],
            end_time=until,
            inputs=plan["inputs"],
            plan=checksum(plan),
        ),
    )
    status, value, lesson = summarize_case(card, test)
    statements = [evidence(test, options, span)]
    if longer:
        statements.append(evidence(test, longer, 6))
    if test in replay:
        trial = replay[test]
        statements.append(
            f"调整一小时后按原规则和实时仓位上限恢复，六小时净收益 {fmt(trial['net'])}，相对原计划 {fmt(trial['delta'])}。"
        )
    if record["combined"]:
        statements.append("中间时点盘口缺失，保留完整两小时的合计损益。")
    if record["skipped"]:
        statements.append("本轮调仓缺少所需行情，原账户未完成预定动作。")
    card.update(after="".join(statements), status=status, lesson=lesson, edge=value)
    return rounded(card)


def revision(card, old, registered):
    current = card["meta"]
    if old:
        same = old["meta"]
        if any(
            current[k] != same[k]
            for k in ("account", "model", "plan", "decision_time", "first_end", "inputs")
        ):
            raise ValueError("已保存的判断发生变化")
        if (
            card["result"] != old["result"]
            or old["counterfactual"]["options"] != card["counterfactual"]["options"]
        ):
            raise ValueError("已保存的成交或首段损益被改动")
        if current["end_time"] < same["end_time"]:
            raise ValueError("复核不能退回早期窗口")
        if (
            old["counterfactual"] == card["counterfactual"]
            and old["status"] == card["status"]
            and old.get("components") == card.get("components")
        ):
            return old
        if registered <= same["available_ms"]:
            raise ValueError("修订时间没有前进")
    if registered < current["end_time"] * 1000:
        raise ValueError("经验生效早于行情结束")
    previous = [] if old is None else list(old["versions"])
    previous.append(
        dict(
            at=registered,
            end=current["end_time"],
            status=card["status"],
            reason="首次复盘"
            if not old
            else "拆分暂缓调仓与额外减仓的增量"
            if "components" in card and "components" not in old
            else "核对新增的六小时行情与恢复结果"
            if current["end_time"] > old["meta"]["end_time"]
            else "核对下一整点的恢复交易",
            evidence=card["after"],
            result=checksum(card["counterfactual"]),
        )
    )
    current["available_ms"] = registered
    current["version"] = len(previous)
    card["versions"] = previous
    return card


def publish_cards(cards, records, through, registered):
    grouped = defaultdict(list)
    seen = set()
    for card in sorted(records, key=lambda x: (x["meta"]["decision_time"], x["card_id"])):
        if card["card_id"] in seen:
            raise ValueError("重复的交易案例")
        seen.add(card["card_id"])
        grouped[card["cycle"]].append(card)
    token = checksum(records)
    folder = cards / "collections" / token
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for group, rows in grouped.items():
        if not re.fullmatch(r"[\u4e00-\u9fff]{4}", group):
            raise ValueError("市场周期名称错误")
        target = folder / (group + ".jsonl")
        body = "".join(
            json.dumps(v, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
            for v in rows
        )
        if target.exists() and target.read_text(encoding="utf-8") != body:
            raise ValueError("经验卡集与版本不一致")
        if not target.exists():
            temp = target.with_suffix(".next")
            temp.write_text(body, encoding="utf-8")
            temp.replace(target)
        files[target.name] = digest(target)
    index = dict(
        collection="collections/" + token,
        files=files,
        through=through,
        available_ms=registered,
        count=len(records),
    )
    current = cards / "index.json"
    if current.exists():
        frozen(cards / "history" / (digest(current) + ".json"), read(current))
    atomic_json(current, index)
    return index


def stage(live, original, aligned, cards, payments, registration):
    records = read(live / "diagnosis/index.json")
    through = records["through"]
    rows = relevant(live, original, aligned)
    existing = ledger(cards)
    old = {entry["card_id"]: entry for batch in existing.values() for entry in batch}
    history = read(payments)
    if history["end"] < through:
        raise ValueError("复盘资金费未覆盖全部时段")
    proposals = {int(p.stem): read(p) for p in sorted((live / "proposals").glob("*.json"))}
    output = []
    for base in records["accounts"]:
        uid = base["key"]
        folder, state, model = rows[uid]
        segments = read(live / "diagnosis" / (uid + ".json"))["rows"]
        for row in segments:
            stamp = row["start"]
            previous = old.get(f"{uid}-{stamp}")
            if previous and previous["meta"]["end_time"] >= stamp + 6 * HOUR:
                output.append(previous)
                continue
            output.append(
                make_card(
                    uid,
                    folder,
                    aligned,
                    live,
                    state,
                    model,
                    segments,
                    row,
                    proposals[stamp],
                    through,
                    history["paid"],
                )
            )
    if len(output) != records["segments"]:
        raise ValueError("复盘未覆盖全部原始结算区间")
    data = checksum([v["result"] for v in output])
    if not registration.exists():
        frozen(registration, dict(through=through, generated_ms=time.time_ns() // 1000000, results=data))
    receipt = read(registration)
    registered = receipt["generated_ms"]
    if (
        receipt["through"] != through
        or receipt["results"] != data
        or registered > time.time_ns() // 1000000 + 2000
    ):
        raise ValueError("交易结果与复盘时间戳不符")
    revised = [
        revision(card if "components" in card else separate(card), old.get(card["card_id"]), registered)
        for card in output
    ]
    if not set(old) <= set(card["card_id"] for card in revised):
        raise ValueError("既有卡片丢失")
    result = publish_cards(cards, revised, through, registered)
    print(
        utc(through),
        result["count"],
        len(rows),
        sum(v["meta"]["version"] > 1 for v in revised),
        result["collection"][-12:],
    )
    return revised
