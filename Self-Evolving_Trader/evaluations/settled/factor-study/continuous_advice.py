from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from copy import deepcopy
from tempfile import TemporaryDirectory
import math
import time
import sys
from sim.group_ledger import advance, read, frozen
from sim.paper import new_account, book_fill, record_hour
from sim.book_receipt import save, validate
from sim.attribution import account, midpoint
from sim.regime_observation import digest
from sim.trader_plans import plan_for
from sim.trader_recovery import restore_target
from sim.trader_view import ACTIONS
from sim.trader_outcomes import adjust
from decision_precedents import batch
from decision_clock import SOURCE, DESK, HOUR, bjt, write_table
from family_report import ROOT

KEY = "8528666e56bf61d4e4cf11ed9a824b63ccf974b14ea9d64d266cf53761ff2e2f"
SPEC = ROOT / "continuous-advice.json"
RAW = read(SPEC)
DESIGN = RAW["design"]
BEGIN = DESIGN["start"]
FIRST = DESIGN["first"]
END = DESIGN["end"]
DIR = DESK / "continuous-review"
OPTIONS = DESIGN["arms"]


@dataclass
class Branch:
    name: str
    variant: int
    model: dict
    state: dict
    folder: Path
    acted: set
    restore: bool
    events: list


def initialize(folder):
    assert digest(SPEC) == KEY and all(digest(Path(k)) == v for k, v in RAW["sources"].items())
    assert begin_valid()
    trial = read(SOURCE / "trial.json")
    assert (
        trial["start"] == BEGIN
        and trial["end"] == END
        and trial["capital"] == 10000
        and len(trial["versions"]) == 18
    )
    accounts = {}
    for uid, version in trial["versions"].items():
        paper = SOURCE / uid / "model.json"
        assert digest(paper) == version
        model = read(paper)
        assert model["spec"]["kind"] == "rate"
        for arm in range(len(OPTIONS)):
            state = new_account(model, version, BEGIN)
            accounts[uid, arm] = Branch(uid, arm, model, state, folder / str(arm) / uid, set(), False, [])
    return accounts


def begin_valid():
    return BEGIN < FIRST < END and RAW["issued_ms"] < FIRST * 1000 and len(OPTIONS) == 5


def position(state):
    return {s: pos["qty"] for s, pos in state["positions"].items()}


def observation(t):
    order = SOURCE / f"events/{t}/decision.json"
    plan = DESK / f"plans/{t}.json"
    market = read(plan)
    receipt = read(DESK / f"received/{t}.json")
    assert market["boundary"] == t and market["source"] == digest(order)
    assert digest(plan) == receipt["sha256"] and market["issued_ms"] <= receipt["stamp"] < t * 1000
    original = read(order)
    assert original["issued_ms"] <= market["started_ms"] < t * 1000
    return original, market


def recommend(branch, plan, registry, reference):
    at = plan["boundary"]
    name = branch.name
    uid = "forward." + name
    baseline = plan["plans"][uid]
    context = {"boundary": at, "universes": {"liquid": plan["market"]}}
    if branch.variant == 0:
        choices = registry
    elif branch.variant == 1:
        choices = {}
    else:
        choices = registry
    proposal = plan_for(
        uid, SOURCE / name, branch.state, branch.model, context, choices, plan["started_ms"], True, 6
    )
    if branch.variant == 0:
        assert proposal["inputs"] == baseline["inputs"]
        assert all(proposal[k] == baseline[k] for k in ("choice", "initial", "category", "references"))
    before = position(branch.state)
    scene = proposal["scene"]
    active = proposal["choice"]
    units = []
    recover = {}
    if branch.variant == 0:
        action = "scheduled"
    elif scene["due"]:
        action = "defer" if active == "defer" else "scheduled"
    elif active == "scheduled" and branch.variant == 4 and branch.restore:
        action = "recover"
        recover = reference
    elif active in ("focus", "half", "exit"):
        requested = scene["vulnerable"] if active == "focus" else list(before)
        units = sorted(
            s
            for s in requested
            if abs(before[s]) > 1.0e-10 and (branch.variant == 3 or s not in branch.acted)
        )
        action = active if units else "repeat_skipped"
    else:
        action = active
    return dict(
        at=at,
        account=name,
        version=branch.variant,
        scheduled=scene["due"],
        initial=proposal["initial"],
        advice=active,
        action=action,
        reason=proposal["category"],
        prior=proposal["references"],
        target=units,
        recovery=recover,
        before=before,
        prior_fill_count=scene["prior_orders"],
        history_end=max((r["end"] for r in proposal["prior"]), default=None),
        activated=max((r["available_ms"] for r in proposal["prior"]), default=None),
        cutoff=scene["cutoff"],
    )


def propose(branches, market):
    registry = {}
    for name, arm in branches:
        if arm:
            continue
        tag = "forward." + name
        proposal = market["plans"][tag]
        registry[tag] = []
        for group in ("portfolio", "forward"):
            if group in market["archive"]:
                registry[tag] += batch(group, market["archive"][group])[proposal["scene"]["model"]]
    pending = [
        recommend(b, market, registry, position(branches[name, 0].state))
        for (name, arm), b in branches.items()
    ]
    assert len(pending) == 90
    return pending


def sell(branch, plan, market, allocation):
    now = market["boundary"]
    state = branch.state
    old = position(state)
    prices = market["entries"]
    costs = state["scenario"]["costs"]
    volume = allocation["volume"]
    executed = []
    for symbol in plan["target"]:
        entry = prices[symbol]
        validate(entry, now, symbol, entry["time"])
        if (
            not now * 1000 <= entry["book"]["E"] <= entry["time"] + 2000
            or entry["time"] >= (now + 120) * 1000
        ):
            raise ValueError("调仓时间不在当前窗口")
        variant = "exit" if plan["action"] == "exit" else "focus"
        result = (
            adjust(old, variant, [symbol], prices, costs, volume, now)
            if variant == "focus"
            else adjust({symbol: old[symbol]}, variant, [], prices, costs, volume, now)
        )
        if result is None:
            continue
        units, cash, commission, deals, _ = result
        if not deals:
            continue
        assert deals == 1
        target = units[symbol]
        mid = midpoint(entry["book"])
        amount = abs(old[symbol] - target) * mid
        slip = costs["slippage"] * (1 + math.sqrt(amount / max(1.0, volume[symbol] * 0.001)))
        quote = dict(costs, slippage=slip)
        fill = book_fill(
            state["positions"][symbol],
            symbol,
            target,
            target * mid / state["capital"],
            entry["book"],
            quote,
            entry["time"],
        )
        assert (
            fill
            and abs(fill["fee"] - commission) < 1.0e-7
            and abs(fill["quantity"] * fill["price"] + commission - cash) < 1.0e-7
        )
        fill["book_sha256"] = save(branch.folder, now, symbol, entry["time"], entry["book"], entry["rules"])
        state["trades"].append(fill)
        executed.append(symbol)
    return executed


def apply(branch, plan, order, market, payment):
    name = branch.name
    current = branch.state
    acted = branch.acted
    assert position(current) == plan["before"] and current["next"] == plan["at"] == market["boundary"]
    settings = deepcopy(order["targets"][name])
    assert bool(settings["due"]) == plan["scheduled"]
    action = plan["action"]
    previous = len(current["trades"])
    if settings["due"]:
        acted.clear()
        branch.restore = False
    if action == "defer":
        settings["due"] = False
    if action == "recover":
        snapshot = deepcopy(current)
        record_hour(snapshot, plan["at"], market["quotes"], books=market["before"])
        equity = snapshot["capital"] + math.fsum(snapshot["mark"]["nav"].values())
        weights, _ = restore_target(
            plan["recovery"], equity, dict(settings, capital=current["capital"]), market
        )
        settings.update(weights=weights, due=True)
        branch.restore = False
    signal = dict(order, targets={name: settings})
    advance(current, branch.folder, name, signal, market, payment, False)
    effective = current["forecasts"][-1]["allocation"]
    forced = effective["due"] and not settings["due"]
    goals = []
    if action in ("half", "focus", "exit") and not forced:
        assert not effective["due"] and not plan["scheduled"]
        goals = sell(branch, plan, market, effective)
        if goals and branch.variant == 4:
            branch.restore = True
        acted.update(goals)
    new = current["trades"][previous:]
    updated = position(current)
    assert not current["invalid"] and len(new) == len({x["symbol"] for x in new})
    planned_reduction = len(plan["target"])
    missed = planned_reduction - len(goals)
    branch.events.append(
        dict(
            **plan,
            forced=bool(forced),
            executed=goals,
            not_filled=missed,
            orders=len(new),
            after=updated,
            volume=math.fsum(abs(x["quantity"] * x["price"]) for x in new),
            fees=math.fsum(x["fee"] for x in new),
        )
    )


def process(branches, t, record):
    events = SOURCE / f"events/{t}"
    prices = read(events / "market.json")
    fees = read(events / "funding.json")
    signal, plan = observation(t)
    pending = propose(branches, plan)
    if t >= FIRST:
        signed = DIR / f"issued/{t}.json"
        proof = read(signed)
        assert proof["source"] == digest(DESK / f"plans/{t}.json")
        assert plan["issued_ms"] <= proof["published"] < 1000 * t
        assert (
            proof["decisions"] == pending
            and proof["terms"] == KEY
            and proof["code"] == digest(Path(__file__))
        )
        record[str(signed)] = digest(signed)
    for f in (
        events / "market.json",
        events / "funding.json",
        events / "decision.json",
        DESK / f"plans/{t}.json",
        DESK / f"received/{t}.json",
    ):
        record[str(f)] = digest(f)
    for branch, move in zip(branches.values(), pending, strict=True):
        assert move["version"] == branch.variant and move["account"] == branch.name
        if move["prior"]:
            assert move["activated"] < plan["started_ms"] and move["history_end"] <= move["cutoff"]
        apply(branch, move, signal, prices, fees)


def forecast(branches, t, record, mode):
    assert FIRST <= t < END
    _, market = observation(t)
    pending = propose(branches, market)
    record = dict(record)
    file = DIR / f"issued/{t}.json"
    snapshot = dict(
        at=t,
        terms=KEY,
        code=digest(Path(__file__)),
        seen=record,
        source=digest(DESK / f"plans/{t}.json"),
        decisions=pending,
    )
    if mode == "write" and not file.exists():
        when = time.time_ns() // 1000000
        assert market["issued_ms"] <= when < t * 1000
        frozen(file, dict(**snapshot, published=when))
    packet = read(file)
    assert market["issued_ms"] <= packet["published"] < 1000 * t and all(
        packet[k] == v for k, v in snapshot.items()
    )
    print(t, len(pending), digest(file), (1000 * t - packet["published"]) / 1000)
    print([(n["account"], n["version"], n["action"]) for n in pending if n["action"] != "scheduled"][:12])


def performance(branch, original, start, stop, quotes):
    data = branch.state
    intervals = [r for r in data["hours"] if start <= r["start"] < stop]
    rows = [r for r in branch.events if start <= r["at"] < stop]
    assert len(rows) == len(intervals) == (stop - start) // HOUR and not any(r["invalid"] for r in intervals)
    _, detail = account(branch.folder, data, start, stop, quotes[start], quotes[stop])
    assert not detail.missing
    before = data["capital"] + math.fsum(
        math.fsum(r["pnl"].values()) for r in data["hours"] if r["end"] <= start
    )
    peak = nav = before
    draw = 0.0
    for h in intervals:
        nav += math.fsum(h["pnl"].values())
        peak = max(peak, nav)
        draw = max(draw, 100 * (1.0 - nav / peak))
    assert abs(nav - before - detail.net) < 1.0e-6
    tag = [branch.name, branch.variant, OPTIONS[branch.variant], bjt(start), bjt(stop)]
    reference = [r for r in original.events if start <= r["at"] < stop]
    altered = sum(r["after"] != b["after"] for r, b in zip(rows, reference, strict=True))
    assert detail.count == sum(r["orders"] for r in rows)
    assert abs(detail.fee - math.fsum(r["fees"] for r in rows)) < 1.0e-6
    return [
        *tag,
        len(intervals),
        before,
        detail.net,
        detail.net / len(intervals),
        draw,
        detail.count,
        detail.fee,
        detail.spread,
        detail.funding,
        detail.reserve,
        detail.price_pnl + detail.spread,
        sum(bool(r["prior"]) for r in rows),
        sum(r["initial"] != r["advice"] for r in rows),
        sum(bool(r["executed"]) for r in rows),
        altered,
        sum(r["action"] == "recover" for r in rows),
        sum(r["not_filled"] for r in rows),
        math.fsum(r["volume"] for r in rows),
    ]


def changed(act):
    if act in ACTIONS:
        return ACTIONS[act]
    return {"recover": "按当前风险预算恢复持仓", "repeat_skipped": "本周期已减过该合约"}[act]


def settle(branches, t, record):
    quotes = {tick: read(SOURCE / f"events/{tick}/before.json") for tick in range(BEGIN, t + 1, HOUR)}
    event = SOURCE / f"events/{t}/market.json"
    record[str(event)] = digest(event)
    quote = read(event)
    assert quote["before"] == quotes[t] and quote["boundary"] == t
    tables = []
    traces = []
    fills = []
    comparisons = []
    spans = [(BEGIN, t)]
    if t > FIRST:
        spans.extend([(BEGIN, FIRST), (FIRST, t)])
    for (uid, arm), branch in branches.items():
        advance(branch.state, branch.folder, uid, None, quote, None, True)
        state = branch.state
        assert not state["invalid"] and state["finished"]
        if arm == 0:
            actual = read(SOURCE / uid / "paper.json")
            known = [r for r in actual["trades"] if r["ts"] < 1000 * t]
            assert state["trades"] == known and state["hours"] == [
                r for r in actual["hours"] if r["end"] <= t
            ]
        for tx in state["trades"]:
            fills.append(
                [uid, arm, tx["ts"], tx["symbol"], tx["quantity"], tx["price"], tx["fee"], tx["book_sha256"]]
            )
        for row, hour in zip(branch.events, state["hours"], strict=True):
            assert row["at"] == hour["start"]
            at = row["at"]
            mode = "事前封存" if at >= FIRST else "历史重演"
            base = branches[uid, 0].events[(at - BEGIN) // HOUR]
            diff = int(base["after"] != row["after"])
            pnl = math.fsum(hour["pnl"].values())
            traces.append(
                [
                    uid,
                    arm,
                    bjt(at),
                    mode,
                    changed(row["initial"]),
                    changed(row["advice"]),
                    changed(row["action"]),
                    int(row["scheduled"]),
                    int(row["forced"]),
                    row["reason"],
                    len(row["prior"]),
                    int(row["initial"] != row["advice"]),
                    "|".join(row["target"]),
                    "|".join(row["executed"]),
                    row["not_filled"],
                    row["orders"],
                    diff,
                    row["fees"],
                    pnl,
                    "|".join(row["prior"]),
                ]
            )
        for start, stop in spans:
            tables.append(performance(branch, branches[uid, 0], start, stop, quotes))
    pairs = [(1, 0), (2, 1), (2, 0), (3, 2), (4, 2)]
    for start, stop in spans:
        focus = {(r[0], r[1]): r for r in tables if r[3] == bjt(start) and r[4] == bjt(stop)}
        for uid, arm in branches:
            if arm:
                continue
            for a, b in pairs:
                first = focus[uid, a]
                prior = focus[uid, b]
                events = [r for r in branches[uid, a].events if start <= r["at"] < stop]
                other = [r for r in branches[uid, b].events if start <= r["at"] < stop]
                revisions = sum(z["advice"] != w["advice"] for z, w in zip(events, other, strict=True))
                changes = sum(z["after"] != w["after"] for z, w in zip(events, other, strict=True))
                edge = first[7] - prior[7]
                pieces = [first[15] - prior[15], *[prior[k] - first[k] for k in (11, 12, 13, 14)]]
                assert abs(sum(pieces) - edge) < 1.0e-6
                if a == 2 and b == 1 and start == BEGIN and not changes:
                    assert abs(edge) < 1.0e-6
                comp = list(
                    zip(branches[uid, a].state["hours"], branches[uid, b].state["hours"], strict=True)
                )
                profits = [
                    (math.fsum(x["pnl"].values()), math.fsum(y["pnl"].values()))
                    for x, y in comp
                    if start <= x["start"] < stop
                ]
                avoid = math.fsum(min(x, 0) - min(y, 0) for x, y in profits)
                miss = math.fsum(max(y, 0) - max(x, 0) for x, y in profits)
                assert abs(edge - avoid + miss) < 1.0e-6
                comparisons.append(
                    [
                        uid,
                        a,
                        b,
                        bjt(start),
                        bjt(stop),
                        len(events),
                        revisions,
                        changes,
                        edge,
                        edge / len(events),
                        first[9] - prior[9],
                        avoid,
                        miss,
                        *pieces,
                    ]
                )
    assert len(comparisons) == len(tables) == 90 * len(spans)
    folder = DIR / str(t)
    folder.mkdir(parents=True, exist_ok=True)
    outputs = dict(
        [
            write_table(folder, k, names, items)
            for k, names, items in [
                (
                    "accounts",
                    "策略 版本 方法 起点北京时间 终点北京时间 完整小时 期初权益 净收益 每小时 最大回撤 成交数 手续费 价差滑点 资金费 平仓成本变动 中间价收益 有历史次数 经验修订次数 减仓时点数 相对原策略持仓差异小时 恢复请求数 目标未成交数 成交额",
                    tables,
                ),
                (
                    "comparisons",
                    "策略 版本 对照 起点北京时间 终点北京时间 完整小时 建议差异数 持仓差异小时 净收益增量 每小时增量 回撤变化 减少的损失 错失的盈利 中间价影响 手续费影响 价差滑点影响 资金费影响 平仓成本影响",
                    comparisons,
                ),
                (
                    "events",
                    "策略 版本 起点北京时间 判断来源 初始动作 检索后动作 实际安排 到期调仓 风控调整 场景 自动引用数 建议有变 目标合约 减仓合约 目标未成交数 成交笔数 仓位不同 手续费 净收益 引用编号",
                    traces,
                ),
                ("fills", "策略 版本 交易毫秒 合约 数量 价格 手续费 盘口摘要", fills),
            ]
        ]
    )
    info = dict(
        first=BEGIN,
        through=t,
        forecast_since=FIRST,
        terms=KEY,
        code=digest(Path(__file__)),
        source=record,
        tables=outputs,
        hours=(t - BEGIN) // HOUR,
        rows=len(traces),
        instruments=18,
        variants=len(OPTIONS),
    )
    frozen(folder / "verified.json", info)
    print(bjt(t), len(traces), len(fills), len(comparisons), digest(folder / "verified.json"))
    for a, b in pairs:
        subset = [r for r in comparisons if r[1:3] == [a, b] and r[3] == bjt(BEGIN) and r[4] == bjt(t)]
        print(
            a,
            b,
            sum(r[6] for r in subset),
            sum(r[7] for r in subset),
            round(math.fsum(r[8] for r in subset) / 18, 6),
            sum(abs(r[8]) > 1e-7 for r in subset),
        )


def execute(t, mode):
    assert BEGIN < t <= END and mode in ("write", "read", "review")
    with TemporaryDirectory() as folder:
        accounts = initialize(Path(folder))
        proof = {}
        for now in range(BEGIN, t, HOUR):
            process(accounts, now, proof)
        if mode in ("write", "read"):
            forecast(accounts, t, proof, mode)
        else:
            settle(accounts, t, proof)


if __name__ == "__main__":
    execute(int(sys.argv[1]), sys.argv[2])
