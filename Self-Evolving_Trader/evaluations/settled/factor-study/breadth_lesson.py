from pathlib import Path
import math
import sys
from sim.attribution import midpoint
from sim.regime_observation import digest
from sim.group_ledger import read
from recovery_order import SEAL, FILE, TARGET, BOOK, DIR, DESIGN, KEY
from decision_archive import archive, table, DESK


def historical(sources):
    root = DESIGN.parent / "breadth-memory"
    review = read(root / "review.json")
    sources[str(root / "review.json")] = digest(root / "review.json")
    for filename in ("persistence.csv", "difference.csv"):
        assert digest(root / filename) == review["tables"][filename]
        sources[str(root / filename)] = review["tables"][filename]
    recorded = table(root / "persistence.csv")
    trials = table(root / "difference.csv")
    duration = DESIGN.parent / "review-horizons"
    check = read(duration / "verified.json")
    sources[str(duration / "verified.json")] = digest(duration / "verified.json")
    for k in ("by-time.csv", "summary.csv"):
        path = duration / k
        assert digest(path) == check["files"][k]
        sources[str(path)] = digest(path)
    shares = table(duration / "by-time.csv")
    changes = table(duration / "summary.csv")
    story = "另按2023年至2026年12月24日的历史模拟复核，以下为各路径四年累计差额的均值。"
    lesson = ""
    for tier, label, repeats in [("regular", "常规", 18), ("pressure", "压力", 12)]:
        rows = [
            r
            for r in recorded
            if r["费用"] == tier
            and r["版本"] == "5"
            and r["对照"] == "0"
            and r["递补"] == "0"
            and int(r["年"]) >= 2023
        ]
        assert len(rows) == 4 * repeats
        matched = next(r for r in trials if r["费用"] == tier and r["版本"] == "5" and r["对照"] == "0")
        first = math.fsum(float(r["实际窗口内变化"]) for r in rows) / repeats
        later = math.fsum(float(r["窗口外变化"]) for r in rows) / repeats
        full = math.fsum(float(r["持续账户净增量"]) for r in rows) / repeats
        assert (
            abs(first + later - full) < 1e-6 and abs(full / 34896 - float(matched["每小时净增量"])) < 1.0e-8
        )
        story += f"{label}费用下，仅在经验支持时减仓，相对原计划在干预后五小时内变化{first:+.2f}，其他时段{later:+.2f}，全程{full:+.2f} USDT。"
        stage = {
            int(item["阶段编号"]): item for item in shares if item["费用"] == tier and item["版本"] == "1"
        }
        assert len(stage) == 4
        assert abs(first - float(stage[0]["净增量"])) < 1.0e-6
        assert abs(later - sum(float(stage[k]["净增量"]) for k in (1, 2, 3))) < 1.0e-6
        if tier == "regular":
            details = stage[1]
            fees = float(details["成本影响"])
            held = float(details["平仓准备影响"])
            residual = float(details["价格影响"]) + float(details["资金费影响"])
            assert abs(fees + held + residual - float(details["净增量"])) < 1.0e-6
            story += f"紧接的小时内，实际交易成本影响{fees:+.2f}，预计平仓成本变化影响{held:+.2f}，价格和资金费合计影响{residual:+.2f} USDT。"
    if not check["screen"]:
        later = [float(r["每小时相对基准"]) for r in changes if r["版本"] == "3"]
        assert len(later) == 2 and max(later) < 0
        lesson += "以包含下一次完整调仓周期的十一小时结果重新筛选后，两种成本情景的每小时净增量仍为负。"
    if not review["accepted"]:
        lesson += "保留原计划。复盘分别核算减仓和恢复时的成交成本与预计平仓成本变动，继续跟踪实际仓位差异。"
    return story, lesson


def entry(t):
    event = read(FILE)
    rule = read(DESIGN)["design"]
    original = DESK / f"plans/{TARGET}.json"
    assert digest(FILE) == SEAL and digest(DESIGN) == KEY
    assert event["time"] < read(original)["issued_ms"] < TARGET * 1000
    assert t in [TARGET + k * 3600 for k in rule["look"]]
    fields = event["indicators"]
    sources = {str(k): digest(k) for k in (DESIGN, FILE, original)}
    for at in (TARGET, t):
        folder = DIR / str(at)
        f = folder / "audited.json"
        confirm = read(f)
        assert confirm["initial"] == SEAL and confirm["design"] == KEY and confirm["until"] == at
        assert confirm["source"] == digest(Path(__file__).with_name("recovery_order.py"))
        sources[str(f)] = digest(f)
        for name, sign in confirm["tables"].items():
            sources[str(folder / name)] = sign
        for when, names in confirm["history"].items():
            for name, sign in names.items():
                sources[str(BOOK / "events" / when / name)] = sign
        for name, sign in confirm["ledger"].items():
            sources[name] = sign
    assert all(digest(Path(k)) == v for k, v in sources.items())
    start_prices = read(BOOK / f"events/{TARGET}/market.json")["before"]
    final_prices = read(BOOK / f"events/{t}/market.json")["before"]
    moves = {s: midpoint(final_prices[s]) / midpoint(start_prices[s]) - 1 for s in start_prices}
    assert len(moves) == 20
    gains = sum(v > 0 for v in moves.values())
    average = math.fsum(moves.values()) / len(moves)
    key = "limits-0"
    result = next(r for r in table(folder / "comparison.csv") if r["账户"] == key)
    arms = [v for v in table(folder / "accounts.csv") if v["账户"] == key]
    assert len(arms) == 5
    shift = float(result["相对维持增量"])
    relative = float(result["相对分散增量"])
    extra = float(result["回撤变化"])
    same = float(result["偏差百分比"]) <= 1
    verdict = "减半净空头通过本期比较" if int(result["符合"]) else "减半净空头未通过本期比较"
    if not same:
        verdict = "两种减仓的实际金额超出可比范围"
    rec = event["books"][key]
    when = "五小时主复核" if t == rule["end"] else f"{(t - TARGET) // 3600} 小时观察"
    desc = f"三个小时分别有 {'、'.join(str(row['up']) for row in fields)} 个合约上涨。六小时主动买入量超过卖出量的合约达到 {fields[-1]['buyers']} 个。按已知建仓中间价，原持仓总额 {rec['gross']:.2f}，净敞口 {rec['net']:.2f} USDT。"
    story = f"{when}。20 个合约平均变动 {100 * average:+.3f}%，其中 {gains} 个上涨。净空头减半相对不动的净收益变化 {shift:+.3f}，相对等额缩减整个组合 {relative:+.3f} USDT，最大回撤变化 {extra:+.4f} 个百分点。"
    lesson = "先检查市场方向是否延续，再核对具体空头与市场的相对变动，以及减仓的实际成交额和交易成本。"
    if not same:
        lesson += "减仓金额不匹配，保留比较差异，避免把金额差误作选币收益。"
    elif average <= 0:
        lesson += "本次市场整体上涨没有延续，保留反转后减仓可能增加损失的情形。"
    elif shift < 0:
        lesson += "市场上涨，净空头减半仍降低收益，应复查空头合约是否个别走弱及交易成本。"
    elif relative <= 0:
        lesson += "减少持仓有帮助，本次保留多头未优于按比例缩减组合。"
    else:
        lesson += "本次针对空头的缩减优于等金额缩减整个组合，按其他独立行情继续复核。"
    extension, recommendation = historical(sources)
    story += extension
    lesson += recommendation
    return dict(
        end=t,
        evidence=sources,
        items=[
            dict(
                id=f"broad-rise-{TARGET}",
                kind="观察已有模拟损益后登记的时间顺序对照",
                asset="反弹减半组合",
                begin=TARGET,
                cut=rule["observed"] // 1000,
                issue=event["time"],
                issuance="记录三个小时涨跌分布与六小时主动成交，冻结五种处置数量",
                issuance_sha=SEAL,
                subject="上涨范围持续扩大时的净空头持仓",
                reason=desc,
                action=rule["targets"],
                risk=rule["opposite"],
                check=rule["decision"],
                result=when + "，" + verdict,
                value=shift,
                judgement=bool(average > 0.0),
                revision=when + "，" + verdict,
                after=story,
                lesson=lesson,
                other=arms,
                transfer=rule["idea"],
                limit="各账户共享行情，多组结果按一次事件处理。",
            )
        ],
    )


def main(t):
    archive(f"broad-coverage-{t}", entry(t), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
