from __future__ import annotations

from collections import defaultdict
import json
import time

from .action_effect import outcome_prior
from .group_ledger import read, frozen
from .loss_diagnostics import series
from .regime_observation import digest
from .trader_view import checksum, input_packet, known_positions, prepare_with_evidence, assess, decision


def related(situation, registry, at, limit):
    category, action, _, _ = assess(situation)
    samples = []
    for card in registry.get(situation.uid, ()):
        meta = card["meta"]
        if (
            meta["end_time"] > situation.cutoff
            or meta["available_ms"] >= at
            or meta["model"] != situation.model
        ):
            continue
        if card["category"] != category or card["decision"]["initial"] != action:
            continue
        context = card["market_context"]
        distance = (
            abs(context["trend"] - situation.trend)
            + abs(context["impulse"] - situation.impulse)
            + 2 * abs(context["breadth"] - situation.breadth)
            + abs(context["ratio"] - situation.ratio)
            + abs(context["net"] - situation.net)
            + 2 * abs(context["gross"] - situation.gross)
        )
        if distance > 3.5:
            continue
        samples.append((distance, -meta["decision_time"], card["card_id"], card))
    seen = []
    examples = []
    for distance, _, _, card in sorted(samples):
        meta = card["meta"]
        left, right = meta["decision_time"], meta["end_time"]
        if any(max(left, a) < min(right, b) for a, b in seen):
            continue
        seen.append((left, right))
        prior = card["decision"]["initial"]
        result = outcome_prior(prior, card["counterfactual"]["options"])
        examples.append(
            dict(
                card_id=card["card_id"],
                model=meta["model"],
                end=right,
                available_ms=meta["available_ms"],
                candidate=prior,
                edge=result["full"],
                pause=result["pause"],
                incremental=result["additional"],
                distance=distance,
            )
        )
        if len(examples) >= limit:
            break
    return examples


def ledger(cards):
    history = defaultdict(list)
    index = cards / "index.json"
    if not index.is_file():
        return history
    manifest = read(index)
    base = cards / manifest["collection"]
    for name, signature in manifest["files"].items():
        path = base / name
        if digest(path) != signature:
            raise ValueError("已发表的经验卡内容有变")
        for row in path.read_text(encoding="utf-8").splitlines():
            card = json.loads(row)
            history[card["meta"]["account"]].append(card)
    return history


def signals_for(folder, state, period, prospective):
    at = period["boundary"]
    origin = folder.parent / "events" / str(at) / "decision.json"
    if origin.exists():
        locked = read(origin)
        if not locked["input_end"] * 1000 <= locked["issued_ms"] < at * 1000 or locked["boundary"] != at:
            raise ValueError("时点或签发时间不匹配")
        return dict(
            boundary=at,
            input_end=locked["input_end"],
            allocation=locked["targets"][folder.name],
            issued=locked["issued_ms"] // 1000,
        ), "原始决策"
    if prospective:
        raw = state.get("pending")
        if not raw or raw["boundary"] != at:
            raise ValueError(f"{folder.name} 尚未生成相应的决策")
        return raw, "原始决策"
    stored = next((item for item in state["forecasts"] if item["boundary"] == at), None)
    if not stored:
        raise ValueError(f"{folder.name} 缺少本时点的决策")
    return stored, "已存决策"


def plan_for(uid, folder, state, model, period, registry, at, prospective, limit):
    raw, kind = signals_for(folder, state, period, prospective)
    spec = model["spec"]
    rate = spec["kind"] == "rate"
    price = not rate
    scope = "price" if price else "liquid"
    packet = input_packet(
        raw,
        rate,
        model.get("capital", model["scenario"]["notional"] * len(spec["symbols"])),
        raw["issued"],
        kind,
    )
    positions, n = known_positions(state["trades"], spec["symbols"], packet["issued"])
    view = period["universes"][scope]
    scenario, risks = prepare_with_evidence(
        uid, state["model"], packet, positions, n, view, scope, model["scenario"]["costs"]
    )
    precedents = related(scenario, registry, at, limit)
    evaluation = decision(scenario, precedents)
    if prospective:
        evaluation["contract_risks"] = risks
    return dict(**evaluation, inputs=checksum([packet, positions, view]), prior=precedents)


def relevant(live, original, aligned):
    sources = {}
    for kind, folder in series(live, original, aligned):
        uid = kind + "." + folder.name
        account = read(folder / "paper.json")
        version = digest(folder / "model.json")
        if uid in sources or version != account["model"]:
            raise ValueError("模型或账户标识不一致")
        sources[uid] = folder, account, read(folder / "model.json")
    return sources


def reconstruct(live, original, aligned, source, until, destination, limit):
    accounts = relevant(live, original, aligned)
    initial = min(data[1]["first"] for data in accounts.values())
    output = {}
    for stamp in range(initial, until, 3600):
        period = read(source / f"{stamp}.json")
        if period["boundary"] != stamp or period["mode"] != "历史重演":
            raise ValueError("重演与实时输入混用")
        batch = {}
        for uid, (folder, state, model) in accounts.items():
            if state["first"] > stamp:
                continue
            batch[uid] = plan_for(uid, folder, state, model, period, {}, stamp * 1000, False, limit)
        record = dict(boundary=stamp, source=checksum(period), mode="历史重演", plans=batch)
        frozen(destination / f"{stamp}.json", record)
        output[stamp] = len(batch)
    print(len(output), sum(output.values()), len(accounts))


def pending_allocation(original, aligned, folder, state, stamp, observed_ms):
    path = original / "share-forecasts" / f"{stamp}.json"
    issued = read(path)
    parent = aligned / "events" / str(stamp) / "decision.json"
    if issued["source"] != digest(parent) or issued["model"][folder.name] != state["model"]:
        raise ValueError("占比对照的上游决策或模型摘要有误")
    signal = issued["signal"]
    if signal["boundary"] != stamp or not read(parent)["issued_ms"] <= signal["issued_ms"] <= observed_ms:
        raise ValueError("占比对照的来源时间无效")
    pending = dict(
        boundary=stamp,
        input_end=signal["input_end"],
        issued=signal["issued_ms"] // 1000,
        allocation=signal["targets"][folder.name],
    )
    return dict(state, pending=pending)


def plan_current(live, original, aligned, cards, stamp, destination, limit):
    target = destination / f"{stamp}.json"
    if target.exists():
        packet = read(target)
        if packet["boundary"] != stamp or packet["mode"] != "事前记录" or packet["issued_ms"] >= stamp * 1000:
            raise ValueError("复盘计划与事前凭据不匹配")
        return packet
    started = time.time_ns() // 1000000
    if not (stamp - 3600) * 1000 < started < stamp * 1000:
        raise ValueError("该轮决策已超出可用时间")
    market = read(live / "regimes" / f"{stamp}.json")
    if market["boundary"] != stamp or market["issued_ms"] > started:
        raise ValueError("市场观测晚于计划起点")
    current = read(live / "diagnosis/index.json")
    if current["through"] != stamp - 3600:
        raise ValueError("上期复盘尚未完成")
    anchors = {row["key"]: row["model"] for row in current["accounts"]}
    library = ledger(cards)
    plans = {}
    for uid, (folder, state, model) in relevant(live, original, aligned).items():
        if anchors[uid] != state["model"]:
            raise ValueError("原策略在事前评估期间变化")
        if folder.parent == live / "adaptive":
            state = pending_allocation(original, aligned, folder, state, stamp, started)
        plan = plan_for(uid, folder, state, model, market, library, started, True, limit)
        if plan["scene"]["issued"] * 1000 > started:
            raise ValueError("计划生成时引用了未来的决策")
        plans[uid] = plan
    finished = time.time_ns() // 1000000
    if set(plans) != set(anchors) or not started <= finished < stamp * 1000:
        raise ValueError("计划没有按时覆盖全部账户")
    packet = dict(
        boundary=stamp,
        issued_ms=finished,
        started_ms=started,
        source=checksum(market),
        mode="事前记录",
        plans=plans,
    )
    frozen(target, packet)
    return packet
