from pathlib import Path
import csv, json, time, shutil, math
from sim.cards import load_cards
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.basket import timestamp, utc
from sim.regime_observation import digest
from microstructure.watch import atomic_json

HOME = Path("knowledge/cards/market_reviews")
PRIOR = "2da54dc825f8a6688549b13615e3cd5731e396d623628be31209faebc770e353"
BASE = Path("evaluations/settled/factor-study/iteration/rebound")
D = BASE / "diagnosis"
INPUTS = [
    "study.json",
    "standard/summary.csv",
    "removed/summary.csv",
    "economics/plan.json",
    "economics/standard/summary.csv",
    "economics/removed/summary.csv",
    *[
        "diagnosis/" + file
        for file in ("outcomes.csv", "assets.csv", "predictions.csv", "receipt.json", "mark-check.json")
    ],
]


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))[1:]


def combined(symbol, cycle, issued, proof):
    signal = read(D / "mark-check.json")[symbol]
    stamp = timestamp(signal["start"])
    assert signal["count"] == 360 and abs(signal["difference"]) < 0.01
    (row,) = [v for v in rows(D / "predictions.csv") if v[0] == signal["start"] and v[1] == symbol]
    _, _, old, new, projected, plain, week, day, risk, aggression, carry, later = [
        float(v) if k > 1 else v for k, v in enumerate(row)
    ]
    assert abs(later - signal["observed"]) < 1e-9
    (detail,) = [
        v
        for v in rows(D / "assets.csv")
        if v[0] == signal["start"] and v[1] == "量价与持仓评分" and v[2] == symbol
    ]
    before, after = map(float, detail[3:5])
    summary = {}
    for v in rows(D / "outcomes.csv"):
        if v[0] != signal["start"]:
            continue
        summary[v[3]] = dict(
            nav=float(v[4]),
            net=float(v[5]),
            price=float(v[6]),
            carry=float(v[7]),
            fees=float(v[8]),
            turnover=float(v[9]),
            drawdown=float(v[10]),
            delta=float(v[11]),
        )
    original = summary["原策略"]
    choice = summary["量价与持仓评分"]
    check = summary["直接预测且核对费用"]
    assert len(summary) == 6 and len(set(x["nav"] for x in summary.values())) == 1
    assert all(
        math.isclose(v["price"] + v["carry"] + v["fees"], v["net"], abs_tol=1.0e-6) for v in summary.values()
    )
    assert math.isclose(choice["delta"], choice["net"] - original["net"], abs_tol=1.0e-6)
    action = "按原计划平空" if before else "暂缓新增空头"
    title = "急跌后是否继续持有空头" if before else "急跌后是否新开空头"
    position = f"已持有 {abs(before):,.1f} 枚空头" if before else "此前未持有该合约"
    reason = (
        f"{symbol} {position}，七天涨跌幅 {week:+.2%}，24 小时涨跌幅 {day:+.2%}，6 小时主动买卖成交额差占比 {aggression:+.2%}。"
        f"按已知开盘价折算的 24 小时资金费合计 {carry:+.1f} 个基点，正值表示多头支付。"
        f"预测下六小时相对同组中位数的收益为 {projected:+.3%}，原策略目标为 {old:+.2%}，加入该评分后目标为 {new:+.2%}。"
    )
    objection = (
        "空头动量仍有延续的可能。原信号已要求退出，在同组中排名靠后也可能与反弹同时发生，且本次预测的负收益很小。"
        if before
        else "主动卖出占优，继续下跌可能带来大额空头收益。但负资金费由空头支付，若价格反弹还会叠加损失。"
    )
    revisit = "检查同一时点可成交数量、下一次资金费及近期波动。若新增空头优势能覆盖交易费用和压力情景下的损失，再检验调仓。"
    example = (
        f"六小时合约涨跌幅 {later:+.2%}。独立核对 360 根分钟标记价格，涨跌幅 {signal['marks']:+.2%}。"
        f"按相同初始持仓、净值 {choice['nav']:,.2f} USDT 和交易成本模型，原计划组合净收益 {original['net']:+,.2f} USDT。"
        f"改为持有 {abs(after):,.1f} 枚空头后，组合净收益 {choice['net']:+,.2f} USDT，相对原策略 {choice['delta']:+,.2f} USDT。"
        f"直接预测收益且先核对费用时为 {check['net']:+,.2f} USDT。"
    )
    lesson = (
        "标准化排名会放大很小的预测差异。需要另算保留空头的预期金额、平仓费用与反弹风险。"
        if before
        else "强烈下跌和高额空头资金费可以同时出现。本次下跌的收益超过资金费，谨慎不入场也有机会成本。"
    )
    earlier = next(
        r
        for r in rows(BASE / "economics/standard/summary.csv")
        if r[0] == "2026" and r[1].startswith("confirm-relative") and r[2] == "直接预测相对收益且检查成本"
    )
    later_set = next(
        r
        for r in rows(BASE / "economics/removed/summary.csv")
        if r[0] == "2026" and r[1].startswith("confirm-relative") and r[2] == "直接预测相对收益且检查成本"
    )
    first = next(
        r
        for r in rows(BASE / "standard/summary.csv")
        if r[0] == "2026" and r[1].startswith("confirm-relative") and r[2] == "量价和持仓复核"
    )
    note = f"每月将本金重置为一万 USDT，2026 年截至 12 月 24 日，6 个启动时点等权计算，加入量价和持仓评分后每小时净收益变化 {float(first[6]):+.3f} USDT。改为直接预测相对收益并核对费用后为 {float(earlier[6]):+.3f} USDT，{earlier[9]} 个起点改善。"
    counter = f"排除 LAB 并按成交额递补后，同一改动的每小时变化 {float(later_set[6]):+.3f} USDT。本例从完整路径增量的极端值中选取，按相同起点重放一次调仓，作为历史分析。"
    invalid = (
        "若前后分期、成本升高、信号延迟和排除主要获利合约后都能改善，且收益不集中于少数事件，再讨论采用。"
    )
    cid = f"rebound-{stamp}"
    return dict(
        card_id=cid,
        fmt=6,
        symbol=symbol,
        cycle=cycle,
        category=title,
        reason=reason,
        credit_R=None,
        market_context=dict(
            source="binance-perp",
            interval="1h",
            weekly=week,
            day=day,
            risk=risk,
            aggression=aggression,
            carry=carry,
            estimate=projected,
            direct=plain,
        ),
        decision=dict(action=action, position=before, risk=objection, invalidate=revisit),
        result=dict(R=None, outcome="历史重演", net=original["net"]),
        counterfactual=summary,
        after=example,
        lesson=lesson,
        falsification=invalid,
        transfer=note,
        counterexample=counter,
        meta=dict(
            source="事后选取的历史案例",
            episode=cid,
            live_eligible=False,
            real_time_start=stamp,
            data_until=stamp - 3600,
            decision_time=stamp,
            end_time=stamp + 21600,
            available_ms=issued,
            version=1,
            evidence=proof,
        ),
        versions=[
            dict(
                at=issued,
                reason="同一起点重放六种选择并保留跨时段反例",
                source=proof["diagnosis/receipt.json"],
            )
        ],
    )


def publish():
    old = HOME / "history" / PRIOR
    if not (old / "index.json").exists():
        assert digest(HOME / "cases.csv") == PRIOR
        old.mkdir(exist_ok=True, parents=True)
        for p in [HOME / "cases.csv", *HOME.glob("*.jsonl"), HOME / "index.json"]:
            shutil.copyfile(p, old / p.name)
    current = read(HOME / "index.json")
    assert digest(old / "cases.csv") == PRIOR
    if digest(HOME / "cases.csv") != PRIOR:
        assert current["history"] == PRIOR
    previous = read(old / "index.json")
    proof = {key: digest(BASE / key) for key in INPUTS}
    record = D / "registered.json"
    if not record.exists():
        frozen(record, dict(ms=time.time_ns() // 1000000, source=proof))
    info = read(record)
    assert proof == info["source"] and previous["available_ms"] < info["ms"]
    with (old / "cases.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.reader(f))
    for symbol, cycle in (("EVAAUSDT", "震荡区间"), ("LABUSDT", "下跌通道")):
        c = combined(symbol, cycle, info["ms"], proof)
        earlier = load_cards(cycle, directory=old)
        assert all(v["card_id"] != c["card_id"] for v in earlier)
        path = HOME / (cycle + ".jsonl")
        temp = path.with_suffix(".temp")
        group = earlier + [c]
        temp.write_text(
            "".join(json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for v in group)
        )
        temp.replace(path)
        assert load_cards(cycle, directory=HOME) == group
        meta = c["meta"]
        action = c["decision"]
        table.append(
            [
                c["card_id"],
                cycle,
                utc(meta["data_until"]),
                utc(meta["decision_time"]),
                c["category"],
                c["reason"],
                action["action"],
                action["risk"],
                action["invalidate"],
                c["after"],
                c["lesson"],
                c["falsification"],
                meta["source"],
                c["transfer"],
                c["counterexample"],
                1,
            ]
        )
    write(HOME / "cases.csv", table[0], table[1:])
    atomic_json(
        HOME / "index.json",
        dict(
            previous,
            history=PRIOR,
            version=previous["version"] + 1,
            case_count=len(table) - 1,
            available_ms=info["ms"],
            rebound=proof,
        ),
    )
    print(len(table) - 1, digest(HOME / "cases.csv"), digest(HOME / "index.json"))


if __name__ == "__main__":
    publish()
