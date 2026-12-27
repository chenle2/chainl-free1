from pathlib import Path
import time, shutil, csv, json, math
from sim.cards import load_cards
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.basket import utc
from sim.live_table import write
from microstructure.watch import atomic_json

HOME = Path("knowledge/cards/market_reviews")
BASE = Path("evaluations/settled/factor-study/iteration/activity")
PRIOR = "6dd03b26e2d0d9bb4f1ca8f1c79ce26e9b05e450bb34e856271b133fb3dbaf57"
CYCLE = "震荡区间"


def main():
    older = HOME / "history" / PRIOR
    if not (older / "index.json").exists():
        assert digest(HOME / "cases.csv") == PRIOR
        older.mkdir(exist_ok=True, parents=True)
        for p in (HOME / "cases.csv", *HOME.glob("*.jsonl"), HOME / "index.json"):
            shutil.copyfile(p, older / p.name)
    assert digest(older / "cases.csv") == PRIOR
    previous = read(older / "index.json")
    ref = "counterfactual-1798315200.json"
    paths = [
        "gate.json",
        "summary.csv",
        "trades.csv",
        "counts.csv",
        ref,
        "../../activity_case.py",
        "../../low_activity.py",
    ]
    proofs = {name: digest(BASE / name) for name in paths}
    approval = BASE / "archive.json"
    if not approval.exists():
        frozen(approval, dict(inputs=proofs, issued_ms=time.time_ns() // 1000000))
    entry = read(approval)
    at = entry["issued_ms"]
    assert proofs == entry["inputs"] and previous["available_ms"] < at
    gate = read(BASE / "gate.json")
    detail = read(BASE / ref)
    t = detail["signal"]
    until = detail["through"]
    snap = detail["context"]
    assert gate["issued_ms"] < at and until * 1000 < gate["issued_ms"]
    with (BASE / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = {(r[0], int(r[4]), r[5]): r for r in list(csv.reader(f))[1:] if r[2] == "双条件"}
    first = rows["2023-01-01", 6, "常规"]
    second = rows["2025-01-01", 6, "常规"]
    cost = rows["2025-01-01", 6, "加成本"]
    delay = rows["2025-01-01", 6, "延迟一小时"]
    options = detail["choices"]
    focus = options["focus"]
    assert math.isclose(options["scheduled"]["net"] + focus["delta"], focus["net"])
    assert float(second[16]) < 0 and float(second[9]) < 0
    explanation = (
        f"原账户持有 {abs(detail['previous']):.1f} 枚 EVAA 空头。24 小时风险调整动量比同组中位数低 {-snap['relative']:.3f}，"
        f"6 小时主动买卖成交额差占比 {snap['imbalance']:+.4%}，近 6 小时平均成交额约为近 72 小时的 {snap['activity']:.1%}，"
        f"24 小时持仓量变化 {snap['interest']:+.2f}%。按开盘价折算的同一时段资金费为 {snap['funding']:+.3f} 个基点，空头收取。"
    )
    instruction = "事前记录选择保留原策略。复盘时检验先平掉 EVAA 空头的一半，其余仓位保持原数量。"
    opposition = "成交和持仓同步下降可能源于空头获利了结，也可能源于买方退出。主动卖出仍然占优，提前平空会损失价格继续下跌时的收益。"
    revisit = "同时核查相对价格、主动买入是否恢复和减仓后再次建仓的成本。若出现单独的反转证据，另行检验。"
    note = (
        f"一小时内，按原策略组合净收益 {options['scheduled']['net']:+.3f} USDT。按整点后 {detail['lag']:.3f} 秒的盘口买回 {detail['quantity']:.1f} 枚，"
        f"成交均价含滑点 {detail['price']:.6f}，手续费 {detail['fees']:.3f} USDT。仅将该空头减半后，组合净收益 {focus['net']:+.3f} USDT，增量 {focus['delta']:+.3f} USDT。"
        f"如果所有持仓都减半，组合净收益 {options['half']['net']:+.3f} USDT。全部退出为 {options['exit']['net']:+.3f} USDT。"
    )
    transfer = (
        f"在每月流动性排名前 20 的合约中逐币去重，空头相对动量低于 −0.85、主动卖出占优、6 小时成交额均值低于 72 小时均值一半、24 小时持仓量下降时，比较先减半六小时再恢复与维持原仓。"
        f"2023 至 2024 年 {first[6]} 次事件的平均增量为 {float(first[9]):+.2f} 个基点。2025 年至 2026 年 12 月 24 日 {second[6]} 次为 {float(second[9]):+.2f} 个基点，"
        f"28 日区块重抽样的 95% 区间为 [{float(second[15]):+.2f}, {float(second[16]):+.2f}]。按原持仓名义额计算，价格、资金费、交易费用分别贡献 {float(second[12]):+.2f}、{float(second[13]):+.2f}、{-float(second[14]):+.2f} 个基点。"
    )
    contra = (
        f"后期加成本、延迟一小时分别为 {float(cost[9]):+.2f}、{float(delay[9]):+.2f} 个基点。单次复盘按一小时可平仓净值比较，历史主检验含六小时后恢复成本。"
        "历史回放仅代表标准化初始空头，合约间可能同步。未平仓量缺失或不满足成交约束的条件单列，小时价格和交易成本由历史行情估算。"
    )
    lesson = "缩量和未平仓量下降只说明交易和存量合约减少，缺少新增买盘的情况下，价格仍可能继续下降。保留原空头策略，暂停仅按这两项条件减仓的改动。"
    check = "在后续独立数据中，如果六小时减仓并恢复扣费后增量的区间下界转正，在高成本、延迟和去除贡献最大合约后仍改善，再复核。"
    key = "activity-" + str(t)
    card = dict(
        card_id=key,
        fmt=6,
        cycle=CYCLE,
        symbol=detail["symbol"],
        category="相对弱势时的空头风险",
        reason=explanation,
        credit_R=None,
        market_context=dict(source="binance-perp", interval="1h", **snap),
        decision=dict(
            action="保留原策略",
            description=instruction,
            risk=opposition,
            invalidate=revisit,
            position=detail["previous"],
        ),
        result=dict(R=None, net=options["scheduled"]["net"], outcome="事后检验"),
        counterfactual=options,
        after=note,
        lesson=lesson,
        falsification=check,
        transfer=transfer,
        counterexample=contra,
        meta=dict(
            source="事前记录与事后提出的备选动作",
            episode=key,
            real_time_start=t,
            data_until=snap["asof"],
            decision_time=t,
            end_time=until,
            available_ms=at,
            live_eligible=False,
            version=2,
            evidence=proofs,
            original_proposal=detail["plan"],
        ),
        versions=[
            dict(at=gate["issued_ms"], reason="根据单次损失提出缩量减仓假设", source=proofs["gate.json"]),
            dict(at=at, reason="同类历史事件未通过预设条件，暂停采用", source=proofs["summary.csv"]),
        ],
    )
    dest = HOME / f"{CYCLE}.jsonl"
    if dest.exists():
        assert load_cards(CYCLE, directory=HOME) == [card]
    else:
        temp = dest.with_suffix(".pending")
        temp.write_text(json.dumps(card, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        temp.replace(dest)
    assert load_cards(CYCLE, directory=HOME) == [card]
    with (older / "cases.csv").open(encoding="utf-8-sig") as f:
        base = list(csv.reader(f))
    x = [
        key,
        CYCLE,
        utc(snap["asof"]),
        utc(t),
        card["category"],
        explanation,
        instruction,
        opposition,
        revisit,
        note,
        lesson,
        check,
        "原账户岭回归空头，复盘动作与历史回放",
        transfer,
        contra,
        2,
    ]
    assert len(x) == len(base[0])
    write(HOME / "cases.csv", base[0], [*base[1:], x])
    atomic_json(
        HOME / "index.json",
        dict(previous, history=PRIOR, version=3, case_count=len(base), available_ms=at, activity=proofs),
    )
    print(len(base), digest(HOME / "cases.csv"), digest(HOME / "index.json"), digest(dest))


if __name__ == "__main__":
    main()
