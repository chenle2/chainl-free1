from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import sys
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.feedback import require
from pilot_public_book import stamp
from pilot_signal_freeze import review
from pilot_arrival_quotes import ROOT as ARRIVAL, data as presented
from pilot_arrival_ledger import match
from feedback_market_sources import DEST as INPUT
from pressure_audit import HOME

RULE = HOME / "simulation-policy-133.json"
KEY = "89d18691822604997c774e4a8fed220bad5b8d5d64a443cc82699ad0d7bcb260"
SPEC = read(RULE)["design"]
START = SPEC["时点"]
HOUR = SPEC["决策前"]
ROOT = Path("evaluations/live/feedback-step")
BEFORE = ROOT / "decision.json"


def sampling(label):
    p = INPUT / label / "results"
    data = read(p / "proof.json")
    require(
        data["closed"] < START * 1000 and data["through"] <= HOUR and data["available"] <= data["closed"],
        "先验数据到期时间不合格",
    )
    require(
        data["source"] == digest(p.parent / "collected.json")
        and all(digest(p / f) == v for f, v in data["files"].items()),
        "反馈表格来源不一致",
    )
    return p, data


def recent(t):
    board, proof = presented(t)
    target = board["result"]["fresh"][0]
    file = ARRIVAL / str(t) / "500.json"
    book = read(file)
    require(proof["file"] == book["reference"] and book["received"] < START * 1000, "报价资料不属于同一时点")
    group = {
        v["symbol"]: v
        for v in book["rows"]
        if v["timely"] and v["received"] < 1000 * (t + 60) and v["event"] >= proof["published"]
    }
    actual = {e["symbol"]: e for e in target["orders"]}
    skipped = dict(target["skipped"])
    results = {}
    for candidate in board["result"]["targets"]:
        name = candidate["symbol"]
        direction = candidate["side"]
        outcome = None
        if name in actual and name in group:
            fill, reason = match(actual[name], 1, group[name])
            outcome = fill is not None
        else:
            reason = skipped.get(name, "缺盘口")
        results[name] = dict(
            time=t,
            side=direction,
            acquired=book["received"],
            allowed=name in actual,
            matched=outcome,
            reason=reason,
            proof=digest(file),
        )
    return results


def choose(observation, marks, sign):
    current = observation.get(str(sign))
    seen = [r for r in marks if r["side"] == sign]
    admitted = [r for r in seen if r["allowed"] and r["matched"] is not None]
    if not current or current["called"] < 2 or not admitted:
        return 1.0, 1.0, "同向证据或后续盘口不足"
    if not admitted[-1]["matched"]:
        return 1.0, 1.5, "最近一次委托不能按限价成交"
    if current["reduced"]:
        return 1.0, 1.5, "同向账户缺少正收益而反向存在正收益"
    if not current["same"]:
        return 1.0, 1.0, "缺乏同向账户"
    return 1.5, 1.0, "同向结果及成交检查通过"


def evidence(label, boundary):
    root, proof = sampling(label)
    records = read(root / "opinions.json")
    seen = defaultdict(list)
    for t in [1798431300, 1798434900]:
        for sym, v in recent(t).items():
            seen[sym].append(v)
    current, sig = review(boundary, False)
    tokens = current["data"]["universe"]
    check = read(root / "demo.json")
    venue = {
        v["name"]: v
        for v in check["checks"]
        if v["kind"] == "信号拒绝" and "name" in v and v["time"] <= proof["available"]
    }
    decisions = {}
    for symbol, weight in zip(tokens, current["data"]["scores"], strict=True):
        if abs(weight) < 0.005:
            continue
        sign = 1 if weight > 0 else -1
        obs = records.get(symbol, {})
        factor, other, why = choose(obs, seen[symbol], sign)
        decisions[symbol] = dict(
            side=sign,
            weight=weight,
            choice=factor,
            opposite=other,
            reason=why,
            reports=seen[symbol],
            opinions=obs.get(str(sign)),
            simulatedRefusal=venue.get(symbol),
            afterRefusal=1.0 if symbol in venue else factor,
        )
    return dict(
        label=label,
        accountRelease=digest(root / "proof.json"),
        decision=sig,
        actualNet=check["net"],
        priorAt=proof["closed"],
        universe=decisions,
        production=False,
    )


def evaluate(label):
    require(
        digest(RULE) == KEY and all(digest(Path(k)) == h for k, h in read(RULE)["inputs"].items()),
        "策略输入发生更改",
    )
    example = evidence(label, HOUR)
    require(read(INPUT / label / "results" / "proof.json")["through"] == HOUR, "不是本时点的决策依据")
    date = stamp()
    require(example["priorAt"] <= date < START * 1000, "时点已过，保留未决")
    frozen(BEFORE, dict(issued=date, plan=KEY, data=example, program=digest(Path(__file__))))
    print("核验时点", START - date / 1000)
    print(
        [
            (n, r["choice"], r["reason"])
            for n, r in example["universe"].items()
            if abs(r["weight"]) * 23.52 >= 5
        ]
    )


if __name__ == "__main__":
    evaluate(sys.argv[1])
