from __future__ import annotations
from pathlib import Path
import sys
from sim.group_ledger import read
from sim.regime_observation import digest
from decision_archive import archive, table, DESK
from decision_clock import bjt
from family_report import ROOT

HOUR = 3600
CLOSE = 1798380000


def record(files, path):
    files[str(path)] = digest(path)
    return read(path)


def facts(folder, proof, key, files):
    data = record(files, folder / proof)
    for name, code in data[key].items():
        file = folder / name
        assert digest(file) == code
        files[str(file)] = code
    return data


def shorts(t, refs):
    start = CLOSE - 4 * HOUR
    assert t in (start + HOUR, CLOSE)
    prior = DESK / f"plans/{start}.json"
    p = record(refs, prior)
    rule = ROOT / "selective-short-review.json"
    request = record(refs, rule)
    assert request["issued_ms"] > (start + HOUR) * 1000
    history = ROOT / "selective-short-review"
    prior_result = facts(history, "checked.json", "files", refs)
    assert digest(rule) == prior_result["plan"]
    data = DESK / "short-specific"

    def replay(when):
        report = facts(data / str(when), "review.json", "tables", refs)
        assert report["plan"] == digest(rule) and report["end"] == when
        assert digest(Path("evaluations/settled/factor-study/short_target.py")) == report["script"]
        return next(row for row in table(data / str(when) / "paired.csv") if row["策略"] == "ridge-short")

    first = replay(start + HOUR)
    final = replay(t)
    assert (
        first["金额可比"] == final["金额可比"] == "1" and first["目标合约"] == final["目标合约"] == "EVAAUSDT"
    )
    raw = float(first["相对持有"])
    last = float(final["相对持有"])
    comparison = float(final["相对分散"])
    known = table(history / "contrasts.csv")

    def difference(tier, control):
        return float(
            next(
                r["每小时增量"]
                for r in known
                if r["情景"] == tier
                and r["策略"] == "ridge-short"
                and r["版本"] == "3"
                and int(r["对照"]) == control
            )
        )

    change = difference("regular", 0)
    peer = difference("regular", 4)
    stress = difference("pressure", 0)
    assert change < 0 and stress < 0 and peer < 0
    sentence = f"18时的原始警告要求缩减全仓。先观察到首小时损益后，于{bjt(request['issued_ms'] // 1000)}另提出只缩减单币的方案。事后重演首小时相对持有为{raw:+.3f} USDT。"
    sentence += f"从18时起共{(t - start) // HOUR}小时，定向缩减EVAA与等额分散减仓的金额偏差为{float(final['差异百分比']):.3f}%，相对原持仓{last:+.3f}，相对分散调整{comparison:+.3f} USDT。"
    sentence += f"历史路径按本金10000 USDT计算，常规成本下定向相对原持仓和等额分散的每小时差分别是{change:+.4f}和{peer:+.4f} USDT，压力成本下相对原持仓{stress:+.4f} USDT。"
    data = request["design"]
    return dict(
        id=f"selective-short-{start}",
        kind="已观察首小时结果后提出的历史重演",
        asset="EVAAUSDT",
        begin=start,
        cut=start - HOUR,
        issue=p["issued_ms"],
        issuance="原时点记录了全账户风险警告，单币处理在首个小时结束后提出",
        issuance_sha=digest(prior),
        subject="反向行情中持有的空头合约表现分化",
        reason=p["plans"]["forward.ridge-short"]["reason"],
        action=data["focus"],
        risk="放宽相对动量门槛通常会增加调仓次数，缩减后可能错过回落，并发生恢复成本。",
        check=data["criteria"],
        result="历史净增量为负，保留原策略",
        value=last,
        judgement=None,
        revision="按完整账户核对单币减仓和等额分散减仓",
        after=sentence,
        lesson="个别小时集中亏损可用于定位风险来源。放宽相对强弱门槛会改变其他时段的操作，应按全部小时扣除成本后再决定。保留这次局部改进和长期退化两项记录。",
        other=[first, final],
        transfer=data["attribution"],
        limit=data["timing"],
    )


def allocations(t, refs):
    folder = DESK / "joint-orders"
    book = folder / "budget-matching"
    early = CLOSE - 6 * HOUR
    assert t in (early + 4 * HOUR, early + 5 * HOUR, CLOSE)
    snapshot = folder / "committed.json"
    original = record(refs, snapshot)
    record(refs, DESK / f"plans/{early}.json")
    stages = ROOT / "allocation-components"
    plan = record(refs, stages.with_suffix(".json"))
    extension = ROOT / "allocation-components-follow.json"
    extra = record(refs, extension)
    policy = record(refs, book / "weights.json")
    assert original["stamp"] < early * 1000 < plan["issued_ms"] < extra["issued_ms"] <= policy["stamp"]
    assert policy["plan"] == digest(extension)
    assert all(digest(Path(k)) == v for k, v in extra["sources"].items())
    receipt = facts(stages, "analysis.json", "files", refs)
    assert receipt["spec"] == digest(stages.with_suffix(".json"))
    outcome = facts(book / str(t), "replay.json", "files", refs)
    assert outcome["policy"] == digest(book / "weights.json") and outcome["through"] == t
    history = table(stages / "increment.csv")

    def ratio(tier, v, baseline):
        return next(
            r for r in history if r["情景"] == tier and int(r["版本"]) == v and int(r["对照"]) == baseline
        )

    before = ratio("regular", 1, 0)
    now = ratio("regular", 3, 2)
    effect = ratio("pressure", 3, 2)
    assert float(now["仓位贡献"]) > 0 and float(now["选币贡献"]) < 0
    assert (
        abs(
            sum(
                float(now[k])
                for k in ("选币贡献", "仓位贡献", "方向贡献", "成本影响", "资金费影响", "退出准备影响")
            )
            - float(now["每小时增量"])
        )
        < 1.0e-7
    )
    same = table(book / str(t) / "comparison.csv")
    raw = next(r for r in same if r["费用"] == "regular" and r["候选"] == "1" and r["基准"] == "0")
    paired = next(r for r in same if r["费用"] == "regular" and r["候选"] == "3" and r["基准"] == "2")
    assert abs(float(paired["全部增量"]) - float(paired["20时前"]) - float(paired["20时后"])) < 1e-6
    delta = float(paired["全部增量"])
    note = f"16时基准合并指令保持不变。{bjt(plan['issued_ms'] // 1000)}另登记多头和空头金额分别配平的研究。用16时的实际盘口回看{(t - early) // HOUR}小时，3/8相对1/3累计差额{float(raw['全部增量']):+.3f}，控制两侧目标金额后差额{delta:+.3f} USDT。"
    note += f"四年历史中常规费用下每小时差额由{float(before['每小时增量']):+.4f}变为{float(now['每小时增量']):+.4f} USDT。配平后选币贡献{float(now['选币贡献']):+.4f}、仓位分配贡献{float(now['仓位贡献']):+.4f}。压力下配平后净增量{float(effect['每小时增量']):+.4f} USDT/小时。"
    note += f"常规费用下按28日区间重采样的95%区间为[{float(now['区块下界']):+.4f}, {float(now['区块上界']):+.4f}]，2022年压力样本的增量{float(now['压力年增量']):+.4f} USDT/小时。"
    return dict(
        id=f"comparable-amounts-{early}",
        kind="原组合已记录后追加的历史归因",
        asset="双策略组合",
        begin=early,
        cut=early - HOUR,
        issue=original["stamp"],
        issuance="原组合以三分之一配置反弹减半策略，后续比较方案单独登记",
        issuance_sha=digest(snapshot),
        subject="长期配置、净敞口与调仓时机",
        reason="较高的长期配置比例和临时调仓都可能改变净收益，需要分开验证。",
        action=plan["design"]["equivalence"],
        risk="目标金额相同仍可能因可成交金额、最小数量和持仓保留规则产生不同敞口。",
        check=plan["design"]["check"],
        result="仓位分配影响为正，保留后续独立检验",
        value=delta,
        judgement=None,
        revision="对照相同预算及配平多空目标后的收益变化",
        after=note,
        lesson="先对照固定比例，再分别核对总持仓、净方向和各合约金额。保留仓位配置的候选改进，并复核不同年度和独立时间段。",
        other=[before, now, effect, raw, paired],
        transfer=plan["design"]["question"],
        limit=extra["design"]["armed"],
    )


def main(t):
    assert t == CLOSE
    refs = {}
    items = [shorts(t, refs), allocations(t, refs)]
    assert all(digest(Path(k)) == v for k, v in refs.items())
    archive(f"review-findings-{t}", dict(end=t, evidence=refs, items=items), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
