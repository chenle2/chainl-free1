from pathlib import Path
import sys
from decision_archive import archive, table
from sim.group_ledger import read
from sim.regime_observation import digest
from weak_observation import TIME, BOOK, ADVICE, GESTURE, PLAN, VERSION
from weak_replay import SEAL


def assess(t):
    assert digest(PLAN) == VERSION and digest(GESTURE) == SEAL
    spec = read(PLAN)
    signal = read(GESTURE)
    assert signal["plan"] == VERSION and signal["eligible"] and t in spec["stops"]
    key = ADVICE / "plans" / f"{TIME}.json"
    sources = {str(key): digest(key), str(GESTURE): SEAL, str(PLAN): VERSION}
    for moment in (TIME, t):
        folder = ADVICE / "weak-long" / str(moment)
        proof = folder / "check.json"
        record = read(proof)
        assert record["program"] == digest(Path(__file__).with_name("weak_replay.py"))
        assert record["plan"] == VERSION and record["registration"] == SEAL and record["through"] == moment
        sources[str(proof)] = digest(proof)
        for f, v in record["files"].items():
            file = folder / f
            assert digest(file) == v
            sources[str(file)] = v
    issued = read(BOOK / "events" / str(TIME) / "decision.json")["issued_ms"]
    assert signal["issued_ms"] < issued < TIME * 1000
    rows = {int(v["编号"]): v for v in table(ADVICE / "weak-long" / str(t) / "effects.csv")}
    pnl = [float(rows[i]["调整后净收益"]) for i in range(5)]
    assert len(rows) == 5 and all(int(r["小时"]) == (t - TIME) // 3600 for r in rows.values())
    assert record["direction"] == (record["relative"] < 0) and all(
        abs(float(r["相对不动"]) + pnl[0] - pnl[i]) < 1.0e-6 for i, r in rows.items()
    )
    identity = "1000PEPE弱于WLD" if record["direction"] else "1000PEPE强于或持平WLD"
    experience = "目标币减半优于三项对照" if record["better"] else "目标币减半未胜过全部三项对照"
    phase = {1: "首小时观察", 6: "主判断", 10: "延长观察"}[(t - TIME) // 3600]
    result = identity + "，" + experience
    values = "、".join(f"{v:+.3f}" for v in pnl)
    terms = signal["checks"][-1]
    assessment = f"截至整点前一小时，1000PEPE的近六小时主动量差为{terms['flow']:+.2f}%，一天持仓量变动为{terms['interest']:+.2f}%，大户持仓比相对整体账户比为{terms['gap']:+.2f}%。"
    description = f"{phase}。1000PEPE相对WLD中间价变动{100 * record['relative']:+.3f}个百分点。维持持仓、只减半1000PEPE、只减半WLD、两个多头各减四分之一、平掉1000PEPE的后续净收益依次为{values} USDT。"
    amounts = [float(rows[i]["实际减仓额"]) for i in (1, 2, 3)]
    action = "对已亏损的多头，先比较组合中另一只多头，再对照分散减仓，分开评估相对方向和组合净额。"
    if not record["direction"] and not record["better"]:
        action += "本次冲突条件出现后相对弱势没有延续，保留反例，复核低排名持续时间和卖压消退的影响。"
    elif record["direction"] and not record["better"]:
        action += "相对弱势持续但实际净收益没有达到预期，应检查减少的敞口金额和交易成本。"
    elif not record["direction"]:
        action += "相对价格方向与净额排序不同，单独核算交易精度、资金费和净方向。"
    else:
        action += "本时段支持选择性降低冲突多头的风险，完整调仓周期仍需另行复核。"
    if t == spec["stops"][-1]:
        prior = ADVICE / "weak-long" / str(spec["stops"][1]) / "check.json"
        past = read(prior)
        sources[str(prior)] = digest(prior)
        action += "六小时主判断支持原动作。" if past["better"] else "六小时主判断未支持原动作。"
    item = dict(
        id=f"long-condition-{TIME}",
        begin=TIME,
        cut=TIME - 3600,
        kind="首次亏损后登记条件并在下一个整点用盘口复核",
        issue=signal["issued_ms"],
        issuance="复核三次行情和原仓位后登记五个可执行动作",
        issuance_sha=SEAL,
        asset="1000PEPEUSDT",
        subject="多头亏损伴随主动卖出与持仓增长",
        reason=spec["hypothesis"] + assessment,
        action=spec["action"],
        risk=spec["risk"],
        check=spec["verification"],
        result=result,
        value=pnl[1] - pnl[0],
        judgement=record["direction"],
        revision=phase + "，" + result,
        after=description,
        lesson=action,
        other={str(k): v for k, v in rows.items()},
        transfer="三个部分减仓方案实际减少的多头名义额依次为"
        + "、".join(f"{v:.2f}" for v in amounts)
        + " USDT。",
        limit=spec["time_scope"],
    )
    return dict(end=t, items=[item], evidence=sources)


def main(stop):
    archive(f"weak-long-revision-{stop}", assess(stop), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
