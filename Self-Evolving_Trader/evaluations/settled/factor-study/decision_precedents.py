from __future__ import annotations
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import json
import math
import sys
from sim.group_ledger import read, frozen
from sim.trader_plans import related
from sim.trader_view import Situation, decision, checksum, ACTIONS, label
from sim.regime_observation import digest
from sim.cards import load_cards
from decision_clock import SOURCE, DESK, HOUR, bjt, write_table

BANK = Path("knowledge/cards")
OUT = DESK / "precedents"
MINIMUM = 4


def index_file(group, token):
    directory = BANK / group
    f = directory / "index.json"
    if digest(f) != token:
        f = directory / "history" / (token + ".json")
    assert digest(f) == token
    return read(f)


@lru_cache(maxsize=24)
def batch(group, token):
    store = index_file(group, token)
    out = defaultdict(list)
    ids = set()
    for name, sha in store["files"].items():
        f = BANK / group / store["collection"] / name
        assert digest(f) == sha
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = r["card_id"]
            meta = r["meta"]
            assert key not in ids and meta["available_ms"] <= store["available_ms"]
            assert meta["end_time"] * 1000 <= meta["available_ms"]
            out[meta["model"]].append(r)
            ids.add(key)
    assert len(ids) == store["count"]
    return out


def contexts(plan, known):
    t = plan["boundary"]
    start = plan["started_ms"]
    index = known[plan["archive"]["review"]]
    assert read(index)["available_ms"] < start
    rows = load_cards(label(plan["market"]), directory=index.parent)
    expected = [
        r["card_id"] for r in rows if r["meta"]["available_ms"] < start and r["meta"]["end_time"] <= t - HOUR
    ]
    assert expected == plan["context_cards"]
    return len(expected)


def reason(first, choice, n):
    if first == "scheduled":
        return "建议本来就是原计划"
    if n < MINIMUM:
        return "同类可用记录未达四份"
    if first == choice:
        return "未满足修订条件"
    return "经验改变建议"


def verify(when, trial, known, proof):
    def signed(f):
        proof[str(f)] = digest(f)
        return read(f)

    written = DESK / "plans" / f"{when}.json"
    file = SOURCE / "events" / str(when) / "decision.json"
    before = signed(file)
    receipt = signed(SOURCE / "witness" / f"{when}.json")
    plan = signed(written)
    ack = signed(DESK / "received" / f"{when}.json")
    assert plan["boundary"] == before["boundary"] == when
    assert receipt["decision"] == plan["source"] == digest(file) and ack["sha256"] == digest(written)
    assert (
        before["issued_ms"]
        <= receipt["received"]
        <= plan["started_ms"]
        <= plan["issued_ms"]
        <= ack["stamp"]
        < when * 1000
    )
    assert set(trial["versions"]) == set(before["targets"])
    assert len(plan["plans"]) == 18
    human = contexts(plan, known)
    results = []
    for name, version in trial["versions"].items():
        uid = "forward." + name
        original = plan["plans"][uid]
        scene = Situation(**original["scene"])
        assert (
            scene.stamp == when
            and scene.uid == uid
            and scene.cutoff == when - HOUR
            and scene.model == version
        )
        candidates = []
        for group in ["portfolio", "forward"]:
            if group in plan["archive"]:
                key = plan["archive"][group]
                assert index_file(group, key)["available_ms"] <= plan["started_ms"]
                candidates += batch(group, key)[version]
        precedent = related(scene, {uid: candidates}, plan["started_ms"], 6)
        assert precedent == original["prior"]
        none = decision(scene, [])
        informed = decision(scene, precedent)
        assert all(informed[k] == original[k] for k in informed)
        first = none["choice"]
        second = informed["choice"]
        assert first == informed["initial"]
        live = sum(r["candidate"] == first and r["edge"] is not None for r in precedent)
        assert all(
            row["available_ms"] < plan["started_ms"] and row["end"] <= scene.cutoff for row in precedent
        )
        results.append(
            (
                name,
                when,
                human,
                len(precedent),
                live,
                first,
                second,
                reason(first, second, live),
                checksum(original),
                plan["started_ms"] - before["issued_ms"],
                informed["references"],
            )
        )
    return results


def match(row, cards):
    name, when, human, count, live, first, second, why, token, duration, refs = row
    uid = "forward." + name
    card = cards[f"{uid}-{when}"]
    meta = card["meta"]
    assert meta["plan"] == token and meta["decision_time"] == when and meta["first_end"] == when + HOUR
    assert card["decision"]["references"] == refs and card["decision"]["choice"] == second
    variations = card["counterfactual"]

    def compare(k):
        options = variations[k]
        if not options or first not in options or second not in options:
            return [None] * 5
        a, b = options[first], options[second]
        base = options["scheduled"]["net"]
        delta = b["net"] - a["net"]
        assert abs((b["delta"] - a["delta"]) - delta) < 1.0e-6
        return [base, a["net"] - base, delta, b["fees"] - a["fees"], int(b["orders"] != a["orders"])]

    c = compare("options")
    assert c[0] is not None and abs(c[0] - card["result"]["net"]) < 1.0e-6
    return [
        name,
        bjt(when),
        human,
        count,
        live,
        int(first != "scheduled"),
        ACTIONS[first],
        ACTIONS[second],
        int(first != second),
        why,
        duration,
        *c,
        *compare("six_hours"),
        *compare("return_after_one"),
        0,
        0.0,
        "|".join(refs),
    ]


def main(stop):
    trial = read(SOURCE / "trial.json")
    start = trial["start"]
    assert start < stop <= trial["end"] and (stop - start) % HOUR == 0
    proof = {str(SOURCE / "trial.json"): digest(SOURCE / "trial.json")}
    report = DESK / "results" / str(stop) / "index.json"
    receipt = read(report)
    proof[str(report)] = digest(report)
    assert receipt["through"] == stop
    snap = receipt["cards"]
    cards = {}
    for file, sha in snap["files"].items():
        path = BANK / "forward" / snap["collection"] / file
        assert digest(path) == sha
        for line in path.read_text(encoding="utf-8").splitlines():
            card = json.loads(line)
            cards[card["card_id"]] = card
    human = BANK / "market_reviews"
    known = {digest(p): p for p in [*human.glob("history/*/index.json"), human / "index.json"]}
    result = []
    for when in range(start, stop, HOUR):
        result.extend(match(row, cards) for row in verify(when, trial, known, proof))
    assert len(result) == len(cards) == snap["count"] == 18 * ((stop - start) // HOUR)
    root = OUT / str(stop)
    root.mkdir(parents=True, exist_ok=True)
    cols = "策略 生效北京时间 同周期人工案例数 自动引用数 同类有结果数 规则建议有变 无经验建议 引用后建议 经验修改建议 修订状态 原计划写入至复盘开始毫秒"
    for prefix in ("首小时", "六小时", "一小时恢复至第六小时"):
        cols += " " + " ".join(
            prefix + suffix
            for suffix in (
                "原计划净收益",
                "规则相对原计划增量",
                "经验相对规则增量",
                "经验引起手续费差",
                "经验引起成交笔数变化",
            )
        )
    cols += " 经验影响已锁定指令数 已锁定账户经验增量 自动引用编号"
    tables = dict([write_table(root, "actions", cols, result)])
    summary = []
    counts = Counter(a[9] for a in result)
    for name in trial["versions"]:
        group = [r for r in result if r[0] == name]
        delta = math.fsum(r[11] for r in group)
        assert (
            abs(
                delta
                - math.fsum(
                    h["pnl"][symbol]
                    for h in read(SOURCE / name / "paper.json")["hours"]
                    if start <= h["start"] < stop
                    for symbol in h["pnl"]
                )
            )
            < 1e-6
        )
        summary.append(
            [
                name,
                len(group),
                sum(r[3] > 0 for r in group),
                sum(r[5] for r in group),
                sum(r[8] for r in group),
                sum(r[26] for r in group),
                delta,
                delta / len(group),
                sum(r[27] for r in group) / len(group),
            ]
        )
    tables.update(
        [
            write_table(
                root,
                "summary",
                "策略 完整小时 有引用次数 初步建议有变次数 经验修改建议次数 影响已锁定指令次数 原账户净收益 原账户每小时净收益 已锁定账户每小时经验增量",
                summary,
            )
        ]
    )
    meta = dict(
        through=stop,
        start=start,
        inputs=proof,
        files=tables,
        code=digest(Path(__file__)),
        rows=len(result),
        reasons=dict(counts),
        referenced=sum(r[3] > 0 for r in result),
        changed=sum(r[8] for r in result),
        replaced=sum(r[26] for r in result),
        detail="原账户下单目标在经验检索前已经固定。差异按单次建议独立对照，重叠时段不合计为账户收益。",
    )
    frozen(root / "evidence.json", meta)
    print(
        len(result),
        meta["referenced"],
        counts,
        meta["changed"],
        meta["replaced"],
        min(r[10] for r in result),
        max(r[10] for r in result),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
