from __future__ import annotations

import math


def triggers(weight, relative, flow, carry):
    if not all(map(math.isfinite, (weight, relative, flow, carry))):
        raise ValueError("单币风险输入含非有限值")
    if abs(weight) <= 0.04:
        return False, False
    side = 1 if weight > 0 else -1
    active = bool(side * relative < -0.85 and side * flow < -0.025)
    payment = bool(side * relative < -0.4 and side * carry > 5.0)
    return active, payment


def risk_evidence(view, weights):
    names = view["symbols"]
    values = (weights, view["relative"], view["imbalance"], view["funding_by_symbol"])
    if any(len(items) != len(names) for items in values) or len(set(names)) != len(names):
        raise ValueError("合约风险输入数量或顺序有误")
    records = []
    for j, (name, weight, relative, flow, carry) in enumerate(zip(names, *values, strict=True)):
        active, payment = triggers(weight, relative, flow, carry)
        if not (active or payment):
            continue
        basis, interest, accounts, gap = view["metrics"][j]
        activity = math.exp(view["activity"][j])
        if not math.isfinite(activity) or not all(
            x is None or math.isfinite(x) for x in (basis, interest, accounts, gap)
        ):
            raise ValueError("合约市场状态数据无效")
        records.append(
            dict(
                symbol=name,
                weight=float(weight),
                relative=float(relative),
                imbalance=float(flow),
                funding=float(carry),
                flow_trigger=active,
                funding_trigger=payment,
                activity_ratio=activity,
                open_interest_change=interest,
                basis=basis,
                accounts=accounts,
                position_gap=gap,
            )
        )
    return records


def explain_risk(records):
    rows = []
    for item in records:
        side = "多头" if item["weight"] > 0 else "空头"
        active, payment = item["flow_trigger"], item["funding_trigger"]
        trigger = "主动成交和资金费" if active and payment else "主动成交" if active else "资金费"
        interest = item["open_interest_change"]
        detail = "持仓量变化缺少记录" if interest is None else f"24 小时持仓量变化 {interest:+.2f}%"
        rows.append(
            f"{item['symbol']} {side}仓位占本金 {abs(item['weight']):.2%}，触发{trigger}条件。"
            f"24 小时风险调整动量相对组内中位数为 {item['relative']:+.4f}，"
            f"6 小时主动买卖成交额差占比 {item['imbalance']:+.4%}，"
            f"按开盘价折算的 24 小时资金费为 {item['funding']:+.4f} 个基点（正值按多头支出计）。"
            f"近 6 小时平均成交额约为近 72 小时的 {item['activity_ratio']:.1%}，{detail}。"
        )
    return "".join(rows)


def position_details(scene, view, holdings, capital):
    if scene.cutoff != view["asof"] or set(holdings) != set(view["symbols"]) or not 0 < capital < math.inf:
        raise ValueError("持仓和行情范围不一致")
    weights = [
        holdings[name] * price / capital for name, price in zip(view["symbols"], view["close"], strict=True)
    ]
    records = risk_evidence(view, weights)
    if tuple(v["symbol"] for v in records) != tuple(scene.vulnerable):
        raise ValueError("风险合约和事前判断不一致")
    return records


def risk_context(plan):
    records = plan.get("contract_risks")
    if records is None:
        return {}
    if [v["symbol"] for v in records] != list(plan["scene"]["vulnerable"]):
        raise ValueError("经验卡与事前合约不一致")
    for row in records:
        flags = triggers(row["weight"], row["relative"], row["imbalance"], row["funding"])
        if not any(flags) or flags != (row["flow_trigger"], row["funding_trigger"]):
            raise ValueError("经验卡触发条件与数值不一致")
    return {"contract_risks": records}
