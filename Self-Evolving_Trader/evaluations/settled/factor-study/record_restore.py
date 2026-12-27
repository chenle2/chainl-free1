from pathlib import Path
import csv, math, json, shutil, statistics, time
from sim.cards import load_cards
from sim.group_ledger import frozen, read
from sim.live_table import write
from sim.basket import utc
from sim.regime_observation import digest
from microstructure.watch import atomic_json

ROOT = Path("evaluations/live/studies-next")
HOME = Path("knowledge/cards/market_reviews")
HISTORY = Path("evaluations/settled/factor-study/iteration/recovery")
MOMENT = 1798318800
CYCLE = "震荡区间"
PRIOR = ROOT / f"restore-{MOMENT}.json"
RESULT = ROOT / f"restore-result-{MOMENT}.json"
INPUT = ROOT.parent / f"regimes/{MOMENT}.json"


def compare():
    proof = read(PRIOR)
    complete = read(RESULT)
    assert (
        digest(PRIOR)
        == complete["prior"]
        == "dd1e49e2c42f859eee90ee70b5d0b64381b969382dc1f82f99f66a688f454a91"
    )
    assert proof["issued_ms"] < MOMENT * 1000 and complete["end"] == MOMENT + 3600
    data = complete["details"]
    assert {r["account"] for r in data} == set(proof["ids"]) and len(data) == 2
    improvement = statistics.mean((r["restore"]["net"] - r["hold"]["net"]) * 1.0e4 / r["base"] for r in data)
    assert math.isclose(improvement, complete["average_bps"], abs_tol=1.0e-7)
    with (HISTORY / "policy.csv").open(encoding="utf-8-sig") as f:
        controls = {(v[0], v[2]): v for v in list(csv.reader(f))[1:] if v[1] == "等权多头"}
    return proof, complete, controls


def make_card(issued):
    proof, result, control = compare()
    rows = result["details"]
    state = read(INPUT)["universes"]["liquid"]
    j = state["symbols"].index("EVAAUSDT")
    signal = {k: state[k][j] for k in ("close", "relative", "imbalance", "funding_by_symbol", "activity")}
    argument = (
        f"EVAA 的 24 小时相对动量为 {signal['relative']:+.4f}，略高于资金费条件所要求的 −0.4 阈值。"
        f"6 小时主动买卖成交额差占比为 {signal['imbalance']:+.4%}，按开盘价折算的 24 小时资金费为 {signal['funding_by_symbol']:+.3f} 个基点。原有两项减仓条件均已解除。"
    )
    decision = "原策略恢复完整多头仓位，对照账户再保留一小时半仓"
    status = (
        "本次恢复有利"
        if result["supported"] is True
        else "本次恢复不利或持平"
        if result["supported"] is False
        else "此次没有有效的恢复交易"
    )
    qty = [round(r["restore"]["qty"], 3) for r in rows]
    net = [float(r["advantage"]) for r in rows]
    mean_fee = statistics.mean(r["restore"]["fees"] for r in rows)
    after = (
        f"两个模拟账户分别恢复 {qty[0]} 和 {qty[1]} 枚，平均手续费 {mean_fee:.4f} USDT。相对继续保持半仓，下一小时净收益分别变化 {net[0]:+.4f} 和 {net[1]:+.4f} USDT。"
        f"按首次调整前的合约名义额归一化后，平均增量 {result['average_bps']:+.2f} 个基点。{status}。"
    )
    base, now, wait = [
        float(control["全部", label][4]) for label in ("原计划", "信号解除立即恢复", "再等一小时")
    ]
    note = f"2023 年至 2026 年 12 月 24 日，按每月一万 USDT、6 种起点回放等权多头，每小时净收益按原计划为 {base:+.4f} USDT，加入减仓并在条件解除后立即恢复为 {now:+.4f} USDT。等待一小时后恢复为 {wait:+.4f} USDT。"
    prior = control["全部", "再等一小时"]
    contrast = (
        f"等待相对立即恢复每小时增量 {float(prior[12]):+.4f} USDT，28 日区块重采样 95% 区间为 [{float(prior[15]):+.4f},{float(prior[16]):+.4f}]。"
        "一次恢复和长期反复减仓应分别核算。两个账户对应同一标的和时段。"
    )
    note2 = "条件解除只能说明原风险指标已越过阈值。恢复仓位需同时估计延后期间的价格变化和再交易费用。历史样本中保留原有等权多头规则净收益最高。"
    return dict(
        card_id=f"restoration-{MOMENT}",
        symbol="EVAAUSDT",
        fmt=6,
        cycle=CYCLE,
        credit_R=None,
        category="风险条件消失后恢复多头",
        reason=argument,
        market_context=dict(source="binance-perp", interval="1h", **signal),
        decision=dict(
            action=decision, risk=proof["risk"], description=proof["expected"], invalidate=proof["failure"]
        ),
        result=dict(R=None, outcome=status, change_bp=result["average_bps"]),
        counterfactual=rows,
        after=after,
        lesson=note2,
        falsification=proof["failure"],
        transfer=note,
        counterexample=contrast,
        versions=[
            dict(at=proof["issued_ms"], reason="价格触发条件解除时登记恢复对照", source=digest(PRIOR)),
            dict(at=issued, reason=status, source=digest(RESULT)),
        ],
        meta=dict(
            version=2,
            source="事前记录与跨时段复核",
            episode=str(MOMENT),
            decision_time=MOMENT,
            real_time_start=MOMENT,
            data_until=state["asof"],
            end_time=MOMENT + 3600,
            available_ms=issued,
            live_eligible=False,
            evidence={
                p.name: digest(p)
                for p in (PRIOR, RESULT, INPUT, HISTORY / "policy.csv", HISTORY / "criteria.json")
            },
        ),
    )


def main():
    compare()
    file = ROOT / f"restore-issued-{MOMENT}.json"
    if not file.exists():
        frozen(file, dict(issued=time.time_ns() // 1000000, prior=digest(HOME / "cases.csv")))
    stamp = read(file)
    prior = stamp["prior"]
    older = HOME / "history" / prior
    if not (older / "index.json").exists():
        assert digest(HOME / "cases.csv") == prior
        older.mkdir(exist_ok=True, parents=True)
        for f in [HOME / "cases.csv", *HOME.glob("*.jsonl"), HOME / "index.json"]:
            shutil.copyfile(f, older / f.name)
    index = read(older / "index.json")
    if digest(HOME / "cases.csv") != prior:
        assert read(HOME / "index.json")["history"] == prior
    assert digest(older / "cases.csv") == prior and stamp["issued"] > max(
        (MOMENT + 3600) * 1000, index["available_ms"]
    )
    entry = make_card(stamp["issued"])
    group = load_cards(CYCLE, directory=older)
    assert all(r["card_id"] != entry["card_id"] for r in group)
    group.append(entry)
    dest = HOME / (CYCLE + ".jsonl")
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(c, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for c in group)
    )
    temp.replace(dest)
    assert load_cards(CYCLE, directory=HOME) == group
    with (older / "cases.csv").open(encoding="utf-8-sig") as stream:
        table = list(csv.reader(stream))
    action = entry["decision"]
    values = [
        entry["card_id"],
        CYCLE,
        utc(MOMENT - 3600),
        utc(MOMENT),
        entry["category"],
        entry["reason"],
        action["action"],
        action["risk"],
        action["description"],
        entry["after"],
        entry["lesson"],
        entry["falsification"],
        entry["meta"]["source"],
        entry["transfer"],
        entry["counterexample"],
        2,
    ]
    assert len(values) == len(table[0])
    write(HOME / "cases.csv", table[0], [*table[1:], values])
    atomic_json(
        HOME / "index.json",
        dict(
            index,
            available_ms=stamp["issued"],
            history=prior,
            version=index["version"] + 1,
            case_count=len(table),
            restoration=entry["meta"]["evidence"],
            caveat="各条案例单列资料截止时点、判断来源和后续复核。与自动执行记录分开，账户之间可能持有相同合约。",
        ),
    )
    print(entry["result"], digest(HOME / "cases.csv"), digest(dest))


if __name__ == "__main__":
    main()
