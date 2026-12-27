from pathlib import Path
import math
import sys
from decision_archive import archive, BOOK, DESK, table
from sim.group_ledger import read
from sim.regime_observation import digest

TRIAL = 1798336800
PLAN = Path("evaluations/settled/factor-study/iteration/minute-fills/entry-percentiles.json")


def evidence(hours):
    assert hours in (1, 6, 12)
    t = TRIAL + 3600 * hours
    orders = DESK / f"plans/{TRIAL}.json"
    files = {str(orders): digest(orders)}

    def checked(file):
        files[str(file)] = digest(file)
        return read(file)

    hypothesis = checked(DESK / f"theses/{TRIAL}.json")
    allocation = checked(DESK / f"theses/allocation-{TRIAL}.json")
    assert hypothesis["issued"] < TRIAL * 1000 and allocation["issued"] < TRIAL * 1000
    basket = checked(DESK / f"theses/reply-{TRIAL}-{hours}.json")
    assert basket["prior"] == digest(DESK / f"theses/{TRIAL}.json") and basket["until"] == t
    paired = checked(DESK / f"results/{t}/paired.json")
    assert paired["plan"] == digest(DESK / f"theses/allocation-{TRIAL}.json") and paired["stamp"] == t
    report = paired["data"]["regime-half/base-relative"]
    assert abs(math.fsum(report["contracts"].values()) - report["delta"]) < 1.0e-7
    for when in range(TRIAL, t + 1, 3600):
        p = BOOK / f"events/{when}/market.json"
        files[str(p)] = digest(p)
        if when < t:
            for doc in ("decision.json", "funding.json"):
                p = BOOK / f"events/{when}" / doc
                files[str(p)] = digest(p)
    comparison = report["delta"]
    before = report["base"]
    actual = report["new"]
    effect = report["price"]
    fixed = (t - TRIAL) // 3600
    assert fixed == hours
    status = {1: "首小时观察", 6: "首轮六小时复核", 12: "两次调仓周期复核"}[fixed]
    basket_gain = basket["values"]["positions-6h"]
    ratio = basket["difference"]
    assert math.isclose(ratio, basket["long"] - basket["short"], abs_tol=1.0e-9)
    assert basket["profitable"] == (basket_gain > 0)
    judgement = "多头组相对占优" if ratio > 0 else "多头组未占优"
    result = "配对交易净盈利" if basket_gain > 0 else "配对交易未胜过空仓"
    if hours == 12:
        result = "继续按六小时调仓后" + result
    primary = hours == 6
    priority = "首轮六小时为主判断。观察时点之间的收益按同一批持仓逐时累计。"
    x = dict(begin=TRIAL, cut=TRIAL - 3600, kind="整点前判断和已留存盘口模拟", transfer=priority)
    basket_card = dict(
        x,
        id=f"position-pair-{TRIAL}",
        issue=hypothesis["issued"],
        issuance="开仓前固定多头与空头名单、主要评价时长和失效条件",
        issuance_sha=basket["prior"],
        asset="流动性组",
        subject="普跌时持仓差异与实际配对收益",
        reason=hypothesis["reason"],
        action="优先持有大户持仓相对账户比最高的四个合约，做空最低的四个合约。每个初始权重12.5%，按成交量限制减小实际仓位。",
        risk=hypothesis["risk"],
        check=hypothesis["failure"],
        value=basket_gain,
        judgement=ratio > 0,
        result=judgement + "，" + result,
        revision=status + "，" + judgement + "，" + result,
        after=f"初始多头组和空头组在{hours}小时内的平均中间价变化为{basket['long']:+.3%}和{basket['short']:+.3%}，相差{100 * ratio:+.3f}个百分点。持仓差异六小时版累计净收益{basket_gain:+.3f} USDT，等权空头{basket['values']['equal-short']:+.3f} USDT，空仓0。",
        lesson="多空组别的相对价格差与按实际可成交数量获得的净收益要分别复核。若卖出侧受容量限制，应核对残余多头仓位受市场方向影响的金额。",
        limit="初始组别固定。第六小时后六小时策略可能调整名单。初始相对强弱只复核原组别。",
        other=basket["values"],
    )
    v = report["contracts"]
    answer = "新增信息带来正增量" if comparison > 0 else "新增信息未提高净收益"
    if not primary:
        answer += "，补充时点"
    allocation_card = dict(
        x,
        id=f"candidate-share-{TRIAL}",
        issue=allocation["issued"],
        issuance="开仓前固定五个合约的权重差和对照组合",
        issuance_sha=paired["plan"],
        asset="1000PEPEUSDT",
        subject="方向接近时检查持仓信息对选币的影响",
        reason=allocation["for_case"],
        action=allocation["preference"],
        risk=allocation["against"],
        check=allocation["check"],
        value=comparison,
        judgement=comparison > 0,
        result=answer,
        revision=status + "，" + answer,
        after=f"{hours}小时内，调整后净收益{actual:+.3f} USDT，原组合{before:+.3f}，差额{comparison:+.3f}。其中市场方向{effect['direction']:+.3f}，选币{effect['selection']:+.3f}，仓位{effect['size']:+.3f}。按合约分解，1000PEPE贡献{v['1000PEPEUSDT']:+.3f}，ENA贡献{v['ENAUSDT']:+.3f}，EVAA贡献{v['EVAAUSDT']:+.3f}。",
        lesson="减少原有多头和新增多头分别计分，再检查空头调整与交易成本。只有组合净增量为正时才记录本轮改善。",
        limit="本轮首次开仓未触发反弹条件。初始变化检验选币信息，在触发反弹条件时还需直接对照未减半方案。",
        other=report,
    )
    items = [basket_card, allocation_card]
    if hours <= 6:
        idea = checked(PLAN)
        for name in ("market.json", "estimated.csv", "by-symbol.csv"):
            indication = BOOK.parent / "indicative" / "1798337706899" / name
            files[str(indication)] = digest(indication)
        directory = DESK / f"short-selection/{TRIAL}-{hours}"
        receipt = checked(directory / "verified.json")
        assert receipt["plan"] == digest(PLAN) and receipt["rows"] == 4845 and not receipt["missing"]
        assert TRIAL * 1000 < idea["issued_ms"] < (TRIAL + 3600) * 1000
        for f, signature in receipt["files"].items():
            assert digest(directory / f) == signature
            files[str(directory / f)] = signature
        cases = table(directory / "summary.csv")
        by_model = {r["账户"]: r for r in cases if r["参照"].endswith("一致")}
        ridge = by_model["ridge-short"]
        same = next(r for r in cases if r["账户"] == "ridge-short" and r["参照"] == "金额接近")
        pressure = by_model["rate-short"]
        rank = float(ridge["净收益百分位"])
        account = (
            "同样持有EVAA和AKE时处于前四分之一" if rank >= 75 else "限定同样持有EVAA和AKE后未进入前四分之一"
        )
        items.append(
            dict(
                x,
                id=f"short-cross-{TRIAL}",
                issue=idea["issued_ms"],
                issuance="建仓约15分钟后查看了行情，第一小时结束前登记同等持仓对照",
                issuance_sha=digest(PLAN),
                asset="EVAAUSDT",
                subject="同类空头内部的选币收益",
                reason="市场过去24小时普跌。岭回归空头和单向空头都选择EVAA。AKE成交上限令岭回归的初始空头金额低于单向空头。",
                action="沿用四个空头各25%的目标约束，重放20个合约中全部四币组合，再限定初始金额和EVAA、AKE入选情况。",
                risk="主导合约和实际开仓金额不一致时，市场方向的贡献会掩盖其余合约的差异。",
                check=idea["revision"],
                kind="首小时盘中登记的对照回放",
                cut=1798337706,
                value=float(ridge["超额"]),
                judgement=rank >= 75,
                result=account,
                revision=status + "，" + account,
                after=f"{hours}小时内，岭回归空头净收益{float(ridge['净收益']):+.3f} USDT。金额接近的{same['组合数']}组中位数{float(same['中位数']):+.3f}，岭回归处在第{float(same['净收益百分位']):.2f}百分位。再限定EVAA、AKE入选情况后，{ridge['组合数']}组中位数{float(ridge['中位数']):+.3f}，岭回归处在第{rank:.2f}百分位。单向空头在对应的{pressure['组合数']}组中处在第{float(pressure['净收益百分位']):.2f}百分位。",
                lesson="先用同方向、同预算的方案估计选币增量，再固定主导合约复核其他合约。盈利但在同类中靠后的方案仍需调整选币。",
                limit="各组合共享同一时段和合约，百分位只描述本次排序。比较条件使用了开仓后的早期表现。",
                other=by_model,
            )
        )
    return dict(end=t, items=items, evidence=files)


def main(hours):
    data = evidence(hours)
    archive(f"same-clock-{TRIAL}-{hours}", data, Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
