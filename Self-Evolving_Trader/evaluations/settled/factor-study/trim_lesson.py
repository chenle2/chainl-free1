from pathlib import Path
import sys
from sim.group_ledger import read
from sim.regime_observation import digest
from decision_archive import DESK, BOOK, table, archive

SOURCE = DESK / "theses/trim-1798340400.json"
SIGNED = "75d056a68721282ddbb43b91346299fa9f18c91d7c80fc765d92d7ca67133df7"


def assess(t):
    assert digest(SOURCE) == SIGNED
    original = read(SOURCE)
    when = original["time"]
    assert t in original["review"] and original["issued"] < 1000 * when
    stamp = DESK / "plans" / f"{when}.json"
    proof = {str(SOURCE): SIGNED, str(stamp): digest(stamp)}
    for moment, pieces in original["sources"].items():
        for name, identity in pieces.items():
            path = BOOK.parent / "indicative" / moment / name
            assert digest(path) == identity
            proof[str(path)] = identity
    for boundary in (when, t):
        folder = DESK / "trim" / str(boundary)
        cert = folder / "evidence.json"
        meta = read(cert)
        assert meta["study"] == SIGNED and meta["through"] == boundary and not meta["rejected"]
        proof[str(cert)] = digest(cert)
        for f, expected in meta["files"].items():
            file = folder / f
            assert digest(file) == expected
            proof[str(file)] = expected
    options = table(DESK / "trim" / str(t) / "summary.csv")
    assert len(options) == 16
    entries = {
        name: {int(row["编号"]): row for row in options if row["账户"] == name} for name in original["cases"]
    }
    first = entries["ridge-short"]
    results = [float(first[k]["后续净收益"]) for k in range(4)]
    delta = results[1] - results[0]
    control = results[1] - results[3]
    risk = float(first[1]["回撤变化"])
    assert (
        abs(delta - float(first[1]["相对不动"])) < 1.0e-6
        and abs(control - float(first[1]["相对等额减仓"])) < 1.0e-6
    )
    assert all(int(row["小时"]) == (t - when) // 3600 for row in options)
    prefer = delta > 1.0e-8 and control > 1.0e-8 and risk <= 0
    phase = "一小时观察" if t == original["review"][0] else "五小时主评价"
    grade = "独立减仓改善收益且回撤未增加" if prefer else "单独减仓没有满足事前条件"
    cost = float(first[1]["实际减仓额"]) - float(first[3]["实际减仓额"])
    detail = "、".join(f"{x:+.3f}" for x in results)
    others = {label: float(record[1]["相对不动"]) for label, record in entries.items()}
    lesson = "集中仓位的浮盈回落时，优先比较减小该合约仓位和减少相同组合敞口的成本与损益。"
    if control <= 0:
        lesson += "本时段应先检验降低组合敞口，单独处理主导合约没有取得更高净收益。"
    elif delta <= 0:
        lesson += "本时段维持原有仓位取得更高或相同的净收益。"
    elif risk > 0:
        lesson += "本时段净收益有改善，整点回撤也增加，需另查持仓方向与回撤时点。"
    else:
        lesson += "本时段可继续检验有选择地减持主导合约。"
    description = f"{phase}。原持仓、EVAA减半、清空EVAA、分散等金额减仓的后续净收益依次为{detail} USDT。EVAA减半比不动{delta:+.3f}，比分散减仓{control:+.3f}，回撤变化{risk:+.4f}个百分点。实际减仓额差异为{cost:+.3f} USDT。"
    evidence = dict(
        id=f"realized-trim-{when}",
        begin=when,
        cut=1798339501,
        kind="盘中查看三次估值后登记、下一整点盘口模拟",
        source="binance-perp",
        issue=original["issued"],
        issuance="下一个整点前先登记四种可执行动作并固定评价时长",
        issuance_sha=SIGNED,
        asset=original["asset"],
        subject="主要盈利合约部分回吐后是否减持",
        reason=original["reason"],
        action=original["decision"],
        risk=original["contrary"],
        check=original["target"],
        result=grade,
        value=delta,
        judgement=prefer,
        revision=phase + "，" + grade,
        after=description,
        lesson=lesson,
        other=entries,
        transfer=f"单独将EVAA减半相对不动，单向空头变动{others['rate-short']:+.3f}，持仓差异六小时变动{others['positions-6h']:+.3f}，反弹减半组合变动{others['regime-half']:+.3f} USDT。",
        limit="一小时和五小时分开复核，回撤以整点估值计算。账户持有相同合约且使用同一盘口。",
    )
    return dict(end=t, items=[evidence], evidence=proof)


def main(t):
    archive(f"trim-revision-{t}", assess(t), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
