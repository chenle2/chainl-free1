from __future__ import annotations
import sys
import math
from pathlib import Path
from sim.regime_observation import digest
from sim.group_ledger import read
from decision_archive import archive, table, DESK
from return_context import B, DIR, KEY, DESIGN, SPEC


def prior():
    source = read(DESIGN)
    assert digest(DESIGN) == KEY and source["issued_ms"] < B * 1000
    receipts = {str(DESIGN): KEY, **source["sources"]}
    script = Path("evaluations/settled/factor-study/return_context.py")
    proof = read(DIR / "proof.json")
    assert proof["program"] == digest(script) and proof["design"] == KEY
    receipts[str(script)] = digest(script)
    receipts[str(DIR / "proof.json")] = digest(DIR / "proof.json")
    receipts.update(proof["sources"])
    for name, v in proof["tables"].items():
        receipts[str(DIR / name)] = v
    info = table(DIR / "reasons.csv")
    assert len(info) == 10 and sum(int(r["恢复前仓位一致"]) for r in info) == proof["matching"]
    assert all(digest(Path(k)) == v for k, v in receipts.items())
    matched = next(r for r in info if r["策略"] == SPEC["lead"])
    market = sum(int(r["行情单独足够"]) for r in info)
    held = sum(int(r["数量单独足够"]) for r in info)
    cutoff = read(DESK / f"plans/{B}.json")["plans"]["forward." + SPEC["lead"]]["scene"]["cutoff"]
    return str(matched["解除来源"]), market, held, proof["matching"], cutoff, receipts


def evaluate(stop):
    diagnosis, market, units, matched, cutoff, receipts = prior()
    assert stop in (B + 3600, SPEC["end"])
    script = Path("evaluations/settled/factor-study/return_effect.py")
    receipts[str(script)] = digest(script)
    for stamp in (B, stop):
        folder = DIR / str(stamp)
        manifest = folder / "verification.json"
        journal = read(manifest)
        assert journal["plan"] == KEY and journal["script"] == digest(script) and journal["through"] == stamp
        receipts[str(manifest)] = digest(manifest)
        receipts.update(journal["known"])
        receipts.update({str(folder / k): v for k, v in journal["files"].items()})
        assert journal["files"]["orders.csv"] == digest(DIR / str(B) / "orders.csv")
    assert all(digest(Path(k)) == v for k, v in receipts.items())
    uid = SPEC["lead"]
    roles = table(folder / "sizing.csv")
    outcomes = table(folder / "effect.csv")
    chosen = next(x for x in outcomes if x["策略"] == uid)
    decision = next(x for x in roles if x["策略"] == uid)
    assert len(roles) == len(outcomes) == 10
    change = float(chosen["恢复相对持有增量"])
    later = float(chosen["后续干预增量"])
    risk = float(chosen["回撤差"])
    market_gain = float(chosen["价格影响"])
    secondary = math.fsum(float(chosen[k]) for k in ("执行影响", "手续费影响", "资金费影响", "估值准备影响"))
    assert (
        abs(change - market_gain - secondary) < 1.0e-6
        and abs(change + later - float(chosen["持续评估收益"]) + float(chosen["保持减仓后收益"])) < 1.0e-6
    )
    clock = "首小时" if stop == B + 3600 else "三小时"
    disposition = (
        "净收益改善且回撤未扩大"
        if change > 1.0e-7 and risk <= 1.0e-7
        else "净收益改善，回撤扩大"
        if change > 1.0e-7
        else "恢复后收益没有改善"
    )
    reason = (
        SPEC["issue"]
        + f"其中{market}个账户单独更新行情即可解除警告，{units}个账户只改变数量也足以解除。岭回归空头属于{diagnosis}。"
    )
    history = f"恢复与保持减仓后持仓的两个版本直接比较，有{matched}个账户的干预前持仓完全相同。另将10个账户各自从同一持仓分别复算。{clock}内，{journal['better']}个账户单次恢复后收益增加。"
    history += f"岭回归空头的参考恢复金额为{float(decision['参考调整金额']):.2f}，实际成交{float(decision['成交金额']):.2f}，剩余持仓名义偏差{float(decision['调整后剩余金额差']):.2f} USDT。一次恢复相对保持减仓后数量，价格影响{market_gain:+.3f}，执行、资金费和估值影响合计{secondary:+.3f}，净收益变化{change:+.3f} USDT。回撤变化{risk:+.4f}个百分点。后续再次干预另贡献{later:+.3f} USDT。"
    if change <= 0.0 and market_gain > 0.0:
        lesson = "恢复时点获得的价格收益低于新增交易和持仓成本。重新评估需要多大反向证据才能支付恢复成本。"
    elif market_gain <= 0.0:
        lesson = "原方向的价格走势没有在恢复后提供正贡献。下次应检查产生旧信号的条件是否仍在，并对照等待一段时间的可成交价格。"
    else:
        lesson = "恢复仓位后获得价格收益。继续核对其他时段的风险恢复是否也能覆盖交易成本。"
    lesson += "按原持仓数量复核警告能否解除，区分仓位收缩和外部行情变化的影响。前置条件或记录不全时单列。"
    return dict(
        end=stop,
        evidence=receipts,
        items=[
            dict(
                id=f"restore-evidence-{B}",
                kind="恢复前保存的原计划及后续配对复算",
                asset="岭回归空头",
                begin=B,
                cut=cutoff,
                issue=read(DESIGN)["issued_ms"],
                issuance="在19时模拟成交前登记恢复条件与比较方案",
                issuance_sha=KEY,
                subject="恢复仓位的依据及后续损益",
                reason=reason,
                action=SPEC["control"],
                risk=SPEC["limits"],
                check=SPEC["test"],
                result=clock + "，" + disposition,
                value=change,
                judgement=bool(market_gain > 0),
                revision=clock + "，" + disposition,
                after=history,
                lesson=lesson,
                other=outcomes,
                transfer="对因减仓而解除的风险信号单独复核。恢复时使用新的资金预算和成交能力。",
                limit=SPEC["limits"],
            )
        ],
    )


def main(stop):
    archive(f"resumption-{stop}", evaluate(stop), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
