from __future__ import annotations
from pathlib import Path
import math
import sys
from decision_archive import archive, table
from sim.attribution import midpoint
from sim.regime_observation import digest
from sim.group_ledger import read
from weak_recurrence import SPEC, CASE, SIGNAL, NOW, BOOK, DESK, MEMBERS
from weak_recurrence_check import verify, KEY


def evidence(t):
    assert t in (NOW + 3600, NOW + 6 * 3600)
    design = verify()
    folder = CASE / str(t)
    details = folder / "verification.json"
    proof = read(details)
    assert proof["through"] == t and proof["design"] == KEY and proof["accounts"] == len(MEMBERS)
    script = Path("evaluations/settled/factor-study/weak_recurring_test.py")
    assert proof["source"] == digest(script)
    decision = DESK / "plans" / f"{NOW}.json"
    assert design["sources"][str(decision)] == digest(decision)
    known = BOOK.parent / "indicative/1798350309867/market.json"
    assert max(v["received"] for v in read(known).values()) <= 1798350309867 < design["registered"]
    seals = {str(f): digest(f) for f in [SPEC, details, script, decision, known]}
    for k, v in proof["items"].items():
        assert digest(folder / k) == v
        seals[str(folder / k)] = v
    for k, records in proof["events"].items():
        for name, sha in records.items():
            path = BOOK / "events" / k / name
            assert digest(path) == sha
            seals[str(path)] = sha
    return design, proof, seals


def recipe(t):
    design, proof, seals = evidence(t)
    folder = CASE / str(t)

    def price(at):
        return midpoint(read(BOOK / f"events/{at}/market.json")["before"][SIGNAL])

    move = price(t) / price(NOW) - 1.0
    raw = table(folder / "results.csv")
    results = {(q["账户"], int(q["编号"])): q for q in raw}
    assert len(raw) == len(results) == len(MEMBERS) * 6
    changed = []
    distinct = {}
    changes = []
    for uid in MEMBERS:
        keep, half, exit_all = (results[uid, k] for k in (3, 4, 5))
        uid_time = half["目标合约持仓成交摘要"]
        delta = float(half["净增量"])
        draw = float(half["回撤变化"])
        assert abs(delta - float(half["后续净收益"]) + float(keep["后续净收益"])) < 1.0e-6
        difference = float(exit_all["净增量"])
        alternative = float(results[uid, 1]["净增量"])
        info = dict(
            账户=uid,
            原剩余量=float(half["期前数量"]),
            调整后=float(half["调整后数量"]),
            再减半增量=delta,
            回撤变化=draw,
            剩余全平增量=difference,
            首次减半增量=alternative,
            是否通过=int(half["符合"]),
        )
        changes.append(info)
        if uid_time in distinct:
            prior = distinct[uid_time]
            assert math.isclose(delta, prior["再减半增量"], abs_tol=1e-6)
        else:
            distinct[uid_time] = info
        changed.append(info["是否通过"])
    assert sum(changed) == proof["passed"] and len(distinct) == proof["active_paths"]
    values = [q["再减半增量"] for q in distinct.values()]
    mean = math.fsum(values) / len(values)
    level = "六小时复核" if t == NOW + 21600 else "一小时观察"
    verdict = f"{len(MEMBERS)} 个账户中 {sum(changed)} 个同时获得正增量且回撤未增加"
    why = f"{level}。{SIGNAL} 中间价变动 {100 * move:+.3f}%。此前减半后再减半的净收益增量为 {min(values):+.3f} 至 {max(values):+.3f} USDT，按 {len(values)} 种不同的该合约持仓和成交记录等权汇总为 {mean:+.3f} USDT。{verdict}。"
    next_step = "同一合约的重复提示需分开核对首次操作和追加操作，比较两次判断之间主动买卖量和相对价格的变化。"
    if t == NOW + 3600:
        next_step += "保留一小时结果，等六小时主观察期结束。"
    elif not any(changed):
        next_step += "本次暂停按相同信号连续追加减仓，优先复查相对走势是否已反转。"
    elif all(changed):
        next_step += "本次追加减仓改善了各账户的结果，后续需用其他独立行情复核这种改善。"
    else:
        next_step += "不同账户的结果有差异，下一次按初始风险、成交数量和中途调仓分别核对。"
    return dict(
        end=t,
        evidence=seals,
        items=[
            dict(
                id=f"repeated-weakness-{NOW}",
                begin=NOW,
                cut=1798350309,
                kind="同一合约重复出现弱势信号的事前对照",
                issue=design["registered"],
                issuance="发生第三次信号后先固定比较动作与观察时段",
                issuance_sha=KEY,
                asset=SIGNAL,
                subject="连续出现弱势信号时的减仓幅度",
                reason=design["observation"],
                action=design["question"],
                risk="弱势持续可能增加损失，价格反弹会使连续减仓减少后续盈利。",
                check=design["criterion"],
                result=level + "，" + verdict,
                value=mean,
                judgement=bool(move < 0),
                revision=level + "，" + verdict,
                after=why,
                lesson=next_step,
                other=changes,
                transfer=design["hypothesis"],
                limit="同一批行情仅计一次。汇总值按目标合约的实际持仓变动去重后等权计算，正式判断逐账户保留。",
            )
        ],
    )


def main(t):
    archive(f"repeat-outcome-{t}", recipe(t), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
