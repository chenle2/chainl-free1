from __future__ import annotations
from pathlib import Path
import sys
from decision_archive import archive, table
from sim.group_ledger import read
from sim.regime_observation import digest
from flow_alternatives import verified_plan, ROOT, KEY, TERMS, EVENT, FILE
from flow_reversal import DESK, BOOK


def entry(stop):
    plan = verified_plan()
    assert stop in (EVENT + 3600, EVENT + 21600)
    doc = DESK / "plans" / f"{EVENT}.json"
    author = Path("evaluations/settled/factor-study/flow_alternatives.py")
    files = {str(p): digest(p) for p in (FILE, doc, author)}
    assert plan["registered"] < read(doc)["issued_ms"] < 1000 * EVENT
    for k, v in plan["sources"].items():
        files[k] = v
    for t in (EVENT, stop):
        directory = ROOT / str(t)
        file = directory / "confirmation.json"
        receipt = read(file)
        assert receipt["plan"] == KEY and receipt["through"] == t and receipt["code"] == digest(author)
        files[str(file)] = digest(file)
        for name, sha in receipt["files"].items():
            files[str(directory / name)] = sha
        for at, events in receipt["events"].items():
            for name, sha in events.items():
                files[str(BOOK / "events" / at / name)] = sha
    assert all(digest(Path(k)) == v for k, v in files.items())
    focus = TERMS["lead"]
    records = [v for v in table(directory / "values.csv") if v["账户"] == focus]
    pairs = table(directory / "paired.csv")
    primary = next((r for r in pairs if r["账户"] == focus), None)
    if primary is None:
        raise ValueError("主要比较资料不完整，必须另列处置失败原因")
    selected = plan["before"][focus]["selected"]
    assert selected == ["EVAAUSDT"]
    sym = selected[0]
    x = receipt["changes"][sym]
    phase = "一小时主判断" if stop == EVENT + 3600 else "六小时复核"
    grade = "指定空头减半通过比较" if int(primary["同时通过"]) else "指定空头减半未通过比较"
    if not int(primary["可比"]):
        grade = "分散减仓与登记目标的金额差异超过百分之一"
    signal = plan["market"]
    coin = plan["fields"][sym]
    reason = f"20 个合约中有 {signal['sell']} 个在六小时内主动卖量较大，最近一小时有 {signal['rising']} 个上涨、{signal['buy']} 个主动买量较大。{sym} 最近一小时涨幅 {100 * coin['recent']:.3f}%，主动买卖量差占比从六小时的 {100 * coin['flow_slow']:.3f}% 变为最近一小时的 {100 * coin['flow_now']:.3f}%。"
    gain = float(primary["对持有增量"])
    excess = float(primary["对分散增量"])
    dd = float(primary["对持有回撤变化"])
    story = f"{phase}。{sym} 盘口中间价变动 {100 * x:+.3f}%。指定减仓相对原持仓的增量为 {gain:+.3f} USDT，相对分散减仓的增量为 {excess:+.3f} USDT，回撤变动 {dd:+.4f} 个百分点。分散减仓额与目标差异 {float(primary['分散偏离目标百分比']):.3f}%。其余账户复用本次行情，仅分账户展示。"
    lesson = "价格和成交量短期反转时，要分别评估降低总敞口和选择减仓合约的效果。"
    if gain <= 0:
        lesson += "本次指定减仓未改善净收益。保留反弹后继续按原信号持仓的比较结果。"
    elif excess <= 0:
        lesson += "此次降低总空头金额有帮助。分散减仓的结果优于或等于定向减仓。"
    else:
        lesson += "本次减仓同时优于原仓和分散减仓，需在其他反转时段检验回撤与执行成本。"
    return dict(
        end=stop,
        evidence=files,
        items=[
            dict(
                id=f"turn-buy-{EVENT}",
                begin=EVENT,
                cut=TERMS["observed"] // 1000,
                kind="观察已有损益后预先登记的模拟对照",
                issue=plan["registered"],
                issuance="先登记快慢周期成交方向和价格的确认条件，再比较减仓方案",
                issuance_sha=KEY,
                asset=sym,
                subject="主动成交转强时的空头仓位",
                reason=reason,
                action=TERMS["primary"],
                risk=TERMS["risk"],
                check=TERMS["tests"],
                result=phase + "，" + grade,
                value=gain,
                judgement=bool(x > 0),
                revision=phase + "，" + grade,
                after=story,
                lesson=lesson,
                other=records,
                transfer=TERMS["idea"],
                limit="样本为同一次市场变化。多个账户持有同一合约，独立事件数按一次计。",
            )
        ],
    )


def main(stop):
    archive(f"flow-intervention-{stop}", entry(stop), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
