from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from microstructure.watch import atomic_json
from .basket import utc
from .group_ledger import read
from .live_table import write
from .loss_attribution import books, midpoint
from .market_state import STATES
from .regime_observation import digest
from .selection_effect import link


HOUR = 3600
GROUP = {"liquid": "成交额组", "price": "币价组"}


def check_forecast(folder, receipt, ranked, accounts):
    ticket = read(receipt)
    step = ticket["boundary"]
    source = folder / f"{step}.json"
    notice = read(source)
    if not (step - HOUR) * 1000 < notice["issued_ms"] <= ticket["issued_ms"] < step * 1000:
        raise ValueError("市场状态或策略排序记录时间无效")
    if (
        receipt.name != f"{step}-issued.json"
        or step != notice["boundary"]
        or ticket["decision"] != digest(source)
    ):
        raise ValueError("市场快照与事前记录不符")
    if ticket["table"] != digest(folder / "suitability.json") or set(ranked["rows"]) != set(accounts):
        raise ValueError("策略排序与对应账户清单不同")
    if ticket["selection"] != [1, 5] or ticket["horizons"] != [1, 6] or set(ticket["ranking"]) != set(GROUP):
        raise ValueError("比较范围与事前登记不符")
    for key, order in ticket["ranking"].items():
        context = notice["universes"][key]
        state = context["slot"]
        if not ranked["end"] <= context["asof"] == step - HOUR or STATES[state] != context["regime"]:
            raise ValueError("状态特征或历史统计晚于可用时间")
        items = []
        for uid, stats in ranked["rows"].items():
            if stats["group"] != key:
                continue
            if stats["version"] != accounts[uid]["summary"]["model"]:
                raise ValueError("验证期间策略发生变化")
            items.append((stats["terms"][state]["score"], uid))
        if [name for _, name in sorted(items, reverse=True)] != order or len(order) < 5:
            raise ValueError("事前排序与冻结数据不一致")
    return ticket, notice


def realized_returns(account, start, end):
    sequence = [r for r in account["rows"] if start <= r["start"] and r["end"] <= end]
    if not sequence or sequence[0]["start"] != start or sequence[-1]["end"] != end:
        return None
    if any(x["end"] != y["start"] for x, y in zip(sequence, sequence[1:])):
        raise ValueError("账户结算区间不连续")
    return math.fsum(r["net"] for r in sequence) / ((end - start) // HOUR)


def realized_market(folder, names, start, end, period_risk):
    mid = []
    for stamp in range(start, end + 1, HOUR):
        current = books(folder, stamp)
        if set(names) - set(current):
            return None
        mid.append([midpoint(current[s]) for s in names])
    log = np.log(np.asarray(mid))
    move = log[-1] - log[0]
    breadth = float(np.mean(move > 0))
    trend = float(np.median(move)) / (period_risk * math.sqrt(len(mid) - 1))
    intraday = np.median(np.diff(log, axis=0), axis=1)
    ratio = math.sqrt(math.fsum(intraday * intraday) / len(intraday)) / period_risk
    state = 1
    if trend > 0.75 and breadth >= 0.6:
        state = 2
    if trend < -0.75 and breadth <= 0.4:
        state = 0
    state += 3 * int(ratio > 1.35)
    return dict(
        state=state,
        label=STATES[state],
        breadth=breadth,
        trend=trend,
        volatility=ratio,
        movement=float(np.mean(np.expm1(move))),
    )


def evaluate(ticket, notice, accounts, folders, step):
    t = ticket["boundary"]
    for key, names in ticket["ranking"].items():
        item = notice["universes"][key]
        for span in ticket["horizons"]:
            end = t + span * HOUR
            base = dict(
                boundary=t,
                through=end,
                horizon=span,
                group=key,
                count=len(names),
                first=names[0],
                market=item["regime"],
                market_id=item["slot"],
                asof=item["asof"],
            )
            if end > step:
                yield dict(**base, status="等待到期")
                continue
            rates = [realized_returns(accounts[k], t, end) for k in names]
            market = realized_market(folders[key], item["symbols"], t, end, item["factors"]["market_vol"])
            if any(v is None for v in rates):
                yield dict(**base, status="结算区间跨越缺失时点")
                continue
            mean = math.fsum(rates) / len(rates)
            selected = math.fsum(rates[:5]) / 5
            last = math.fsum(rates[-5:]) / 5
            yield dict(
                **base,
                status="已核对",
                top=rates[0],
                five=selected,
                mean=mean,
                bottom=last,
                top_minus_group=rates[0] - mean,
                five_minus_group=selected - mean,
                actual=market,
                rank=1 + sum(q > rates[0] + 1.0e-8 for q in rates),
            )


def build(live, original, aligned):
    folder = live / "regimes"
    diagnosis = live / "diagnosis"
    report = read(diagnosis / "index.json")
    step = report["through"]
    controls = {x["key"]: read(diagnosis / (x["key"] + ".json")) for x in report["accounts"]}
    if any(r["through"] != step for r in controls.values()):
        raise ValueError("归因时点不匹配")
    ranked = read(folder / "suitability.json")
    sources = {"price": original, "liquid": aligned}
    audited = []
    last = None
    for path in sorted(folder.glob("*-issued.json")):
        ticket, notice = check_forecast(folder, path, ranked, controls)
        last = dict(ticket=ticket, notice=notice)
        audited.extend(evaluate(ticket, notice, controls, sources, step))
    if not last:
        raise ValueError("缺少事前判断")
    link(folder, audited, controls, diagnosis / "contracts.csv")
    published = dict(
        through=step, first=ranked["first"], end=ranked["end"], latest=last, observations=audited
    )
    write(
        folder / "scores.csv",
        [
            "判断 UTC",
            "结算 UTC",
            "组别",
            "观察小时",
            "事前状态",
            "首位账户",
            "账户数",
            "核对结果",
            "首位每小时净收益",
            "前五平均每小时净收益",
            "全组平均每小时净收益",
            "后五平均每小时净收益",
            "首位相对全组",
            "前五相对全组",
            "首位账户实际名次",
            "随后行情",
            "随后等权涨跌幅",
            "随后上涨占比",
        ],
        [
            [
                utc(r["boundary"]),
                utc(r["through"]),
                GROUP[r["group"]],
                r["horizon"],
                r["market"],
                r["first"],
                r["count"],
                r["status"],
                *[
                    r.get(k)
                    for k in ("top", "five", "mean", "bottom", "top_minus_group", "five_minus_group", "rank")
                ],
                *[(r.get("actual") or {}).get(k) for k in ("label", "movement", "breadth")],
            ]
            for r in audited
        ],
    )
    atomic_json(folder / "scores.json", published)
    print(utc(step), len(controls), len(audited), sum(x["status"] == "已核对" for x in audited))
    return published


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--live", type=Path, required=True)
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--aligned", type=Path, required=True)
    args = cli.parse_args()
    build(args.live, args.original, args.aligned)


if __name__ == "__main__":
    main()
