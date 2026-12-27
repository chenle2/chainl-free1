from pathlib import Path
import csv, math, statistics, json, shutil, time
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.cards import load_cards
from sim.live_table import write
from sim.basket import utc
from microstructure.watch import atomic_json

ROOT = Path("evaluations/live/studies-next")
HOME = Path("knowledge/cards/market_reviews")
MOMENT = 1798315200
REPORT = ROOT / f"compare-{MOMENT}.json"
PRIOR = ROOT / f"conditions-{MOMENT}.json"
TERMS = ROOT / f"exposure-{MOMENT}.json"
CYCLE = "震荡区间"
FIRST = "EVAAUSDT"
SECOND = "GIGGLEUSDT"


def compare():
    check = read(PRIOR)
    review = read(REPORT)
    info = read(TERMS)
    assert check["issued_ms"] < MOMENT * 1000 and check["decision"] == MOMENT
    assert review["end"] == check["expires"] == MOMENT + 3600
    assert (
        review["plan"] == digest(PRIOR) == "afc862af6a8a78e10e1fc377fd123074c32e707f9bb94ad5f929f72aef7227e3"
    )
    results = {}
    for name in (FIRST, SECOND):
        spec = check["items"][name]
        summary = review["results"][name]
        fills = summary["records"]
        assert set(spec["ids"]) == {r["uid"] for r in fills}
        for r in fills:
            (rec,) = info["risks"][r["uid"]]["records"]
            assert rec["symbol"] == name
            assert rec["weight"] > 0 and [rec["flow_trigger"], rec["funding_trigger"]] == spec["triggers"]
            assert math.isclose(r["bps"], 10000 * r["net"] / r["base"], abs_tol=1e-8)
        edge = statistics.mean(r["bps"] for r in fills)
        assert abs(edge - summary["bps"]) < 1.0e-7
        results[name] = dict(
            count=len(fills),
            bps=edge,
            per_account=statistics.mean(r["net"] for r in fills),
            cost=math.fsum(r["fees"] for r in fills),
            funding=math.fsum(r["funding"] for r in fills),
            trades=sum(r["action_count"] for r in fills),
        )
    gap = results[FIRST]["bps"] - results[SECOND]["bps"]
    assert (gap > 0.0) == review["supported"] and math.isclose(gap, review["difference"], abs_tol=1.0e-7)
    return check, results, gap


def make_card(issued):
    plan, results, diff = compare()
    a, b = results[FIRST], results[SECOND]
    why = []
    for name in (FIRST, SECOND):
        t = plan["items"][name]
        why.append(
            f"{name} 的 24 小时相对动量为 {t['relative']:+.4f}，6 小时主动买卖成交额差占比 {t['flow']:+.4%}，24 小时资金费折合 {t['carry']:+.3f} 个基点。"
        )
    why.append(
        "两只多头合约均触发相对走弱和资金费条件。EVAA 还同时满足相对动量低于 −0.85、主动买卖成交额差占比低于 −2.5% 的条件。"
    )
    risk = "两者的波动、交易深度和持仓组合不同。十个账户对应两个合约，按合约等权比较，原账户其他交易保留。"
    text = (
        f"以首次调整时该合约原持仓金额为基准，后续一小时保留半仓的净增量分别为 EVAA {a['bps']:+.2f} 个基点、GIGGLE {b['bps']:+.2f} 个基点。"
        f"两者差额为 {diff:+.2f} 个基点，期间额外调整 {a['trades'] + b['trades']} 笔，"
        f"增量账本合计手续费 {a['cost'] + b['cost']:.4f} USDT，资金费净支出 {a['funding'] + b['funding']:.4f} USDT。"
    )
    status = "符合本次事前排序" if diff > 0 else "本次事前排序被推翻"
    lesson = (
        status
        + "。对已减至目标的持仓，重复信号只更新目标，避免按剩余仓位再次减半。另行核对相对走势、主动成交和资金费各自的贡献。"
    )
    return dict(
        card_id=f"paired-signals-{MOMENT}",
        symbol="EVAAUSDT / GIGGLEUSDT",
        fmt=6,
        cycle=CYCLE,
        credit_R=None,
        reason="".join(why),
        category="同方向信号重复时的持仓管理",
        market_context=dict(source="binance-perp", interval="1h", items=plan["items"]),
        decision=dict(
            action="保持原策略对应合约仓位的一半",
            description=plan["hypothesis"],
            risk=risk,
            invalidate=plan["criterion"],
        ),
        after=text,
        result=dict(R=None, outcome=status, spread_bps=diff),
        counterfactual=results,
        lesson=lesson,
        falsification=plan["criterion"],
        transfer="后续按相同合约和方向，在不同日期比较只满足一项与同时满足两项条件的增量。",
        counterexample="两个合约各构成一次观察，不按账户数量扩大样本量。保留原策略并继续观察。",
        versions=[
            dict(at=plan["issued_ms"], reason="公布事前判断", source=digest(PRIOR)),
            dict(at=issued, reason=status, source=digest(REPORT)),
        ],
        meta=dict(
            version=2,
            source="事前记录与配对复核",
            episode=str(MOMENT),
            decision_time=MOMENT,
            real_time_start=MOMENT,
            data_until=MOMENT - 3600,
            end_time=MOMENT + 3600,
            available_ms=issued,
            live_eligible=False,
            evidence={p.name: digest(p) for p in (PRIOR, REPORT, TERMS)},
        ),
    )


def main():
    compare()
    file = ROOT / f"paired-issued-{MOMENT}.json"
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
            paired=entry["meta"]["evidence"],
            caveat="各条案例单列资料截止时点、判断来源和后续复核。与自动执行记录分开，账户之间可能持有相同合约。",
        ),
    )
    print(entry["result"], digest(HOME / "cases.csv"), digest(dest))


if __name__ == "__main__":
    main()
