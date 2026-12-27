from pathlib import Path
from sim.group_ledger import read
from sim.regime_observation import digest
from decision_archive import DESK, table, archive

START = 1798340400
STOP = 1798344000
HIST = Path("evaluations/settled/factor-study/iteration/minute-fills")
ROOT = HIST / "gain-pullback"


def main():
    plan = HIST / "gain-pullback.json"
    grade = ROOT / "regular-results.json"
    proof = read(grade)
    assert proof["plan"] == digest(plan) == "17a59e26dcc03a9c3764fec353d476d89e155051bdab6c31b07fe723f90d223b"
    assert proof["missing"] == 0 and not any(proof["admitted"].values())
    evidence = {
        str(p): digest(p)
        for p in [
            grade,
            plan,
            DESK / "plans" / f"{START}.json",
            DESK / "notes" / f"trim-revision-{STOP}.json",
        ]
    }
    for name, code in proof["files"].items():
        file = ROOT / name
        assert digest(file) == code
        evidence[str(file)] = code
    data = table(ROOT / "regular-summary.csv")
    records = {r["策略"]: r for r in data if r["方式"] == "1" and r["剔除LAB"] == "0"}
    assert len(records) == 3 and all(float(x["增量"]) < 0 for x in records.values())
    ridge = records["ridge-short"]
    saved = float(ridge["原亏损变化"])
    forgone = float(ridge["原持平盈利变化"])
    net = float(ridge["增量"])
    assert abs(saved + forgone - net) < 1.0e-7
    example = read(DESK / "notes" / f"trim-revision-{STOP}.json")["data"]["items"][0]
    assert example["value"] > 0
    outcomes = "、".join(
        f"{float(records[s]['增量']):+.4f}" for s in ("ridge-short", "regime-half", "relative-ratio-buffer")
    )
    reason = (
        "11:00按盘口模拟将EVAA空头减半，随后一小时岭回归空头比不动少亏"
        + f"{example['value']:.3f} USDT。以同一动作在历史上遇到类似回吐时的收益检验能否推广。"
    )
    text = f"四年历史中，岭回归、反弹减半与持仓差异优先留仓组合的每小时净收益增量依次为{outcomes} USDT。按所有自然小时分摊，岭回归在原亏损小时挽回{saved:.4f}，在原盈利或持平小时损失{-forgone:.4f}。净增量{net:+.4f}，其中额外交易成本{float(ridge['成本变化']):.4f} USDT/小时。"
    title = "当次减仓有利，历史同类规则净收益下降"
    item = dict(
        id=f"trim-historical-{START}",
        begin=START,
        cut=1798339501,
        kind="查看本轮一小时结果后登记的历史类比",
        issue=read(plan)["issued_ms"],
        issuance="保留原有模拟，冻结相似场景及历史检验方式",
        issuance_sha=digest(plan),
        asset="EVAAUSDT",
        subject="浮盈回吐后减半是否适用于其他时段",
        reason=reason,
        action="保留原组合及个别合约减半对照，记录30分钟、45分钟的相对价格，下一整点再做减仓比较。",
        risk="获利空头在短暂反弹后仍可能继续获利。减仓同时增加成交成本，放弃后续收益。",
        check="在相同本金和实际成交约束下，若减仓相对不动至少三年为正，去除LAB递补后仍为正、年度平均回撤增幅不超过1个百分点，再用更高费用和延迟复核。",
        result=title,
        value=net,
        judgement=False,
        revision=title,
        after=text,
        lesson="将盈利回吐作为核对信号。保留原策略，比较方向暴露、持仓期限和成交成本。先确认减仓保留的利润大于错失盈利，才考虑采纳。",
        other=records,
        transfer="2023年至2026年12月24日。三种账户分开比较，原盈利与原亏损时段均纳入。保存6个起点和3种常规成交延迟。",
        limit="历史触发条件取分钟成交价格，只是当前三次盘口估值的近似。首轮EVAA的五小时结论需要到16:00另行复核。",
    )
    archive("trim-transfer-1798340400", dict(end=STOP, items=[item], evidence=evidence), Path(__file__))


if __name__ == "__main__":
    main()
