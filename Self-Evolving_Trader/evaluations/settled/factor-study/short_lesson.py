import sys
from pathlib import Path
from decision_archive import table, archive, DESK, BOOK
from sim.regime_observation import digest
from sim.group_ledger import read
from short_plan import TIME, PLAN, SIGNATURE, FILE
from sequential_book import KEY, TIMING, OUTPUT, QUOTE


def entry(t):
    assert t in (TIME + 3600, TIME + 10800)
    source = read(PLAN)
    files = {str(f): digest(f) for f in (PLAN, FILE, QUOTE, DESK / f"plans/{TIME}.json")}
    assert digest(PLAN) == SIGNATURE and digest(FILE) == KEY and read(QUOTE)["protocol"] == TIMING
    protect = PLAN.parent / "short-ordering.json"
    assert digest(protect) == TIMING
    files[str(protect)] = TIMING
    assert read(FILE)["registered"] < read(BOOK / f"events/{TIME}/decision.json")["issued_ms"]
    for observe in (TIME, t):
        folder = OUTPUT / str(observe)
        file = folder / "verified.json"
        results = read(file)
        assert results["through"] == observe and results["quote"] == digest(QUOTE) and results["seal"] == KEY
        assert results["code"] == digest(Path(__file__).with_name("switch_short.py"))
        files[str(file)] = digest(file)
        for f, s in results["files"].items():
            assert digest(folder / f) == s
            files[str(folder / f)] = s
    records = table(OUTPUT / str(t) / "choices.csv")
    assert len(records) == 4 and [int(r["编号"]) for r in records] == list(range(4))
    chosen = records[3]
    shift = results["moves"]["AKEUSDT"] - results["moves"]["SOLUSDT"]
    labels = "、".join(f"{float(r['后续净收益']):+.3f}" for r in records)
    stage = "三小时主判断" if results["main"] else "一小时观察"
    reason = "已按先后顺序完成换仓" if chosen["情况"] == "已换仓" else chosen["情况"]
    relative = "AKE表现强于SOL" if shift > 0 else "AKE表现未超过SOL"
    state = "换仓满足收益与回撤条件" if results["accepted"] else "换仓未满足收益与回撤条件"
    if results["accepted"] is None:
        state = reason
    story = f"{stage}。AKE相对SOL的中间价变动为{100 * shift:+.3f}个百分点。保留、减半、退出、换仓四种方案分别取得{labels} USDT。与继续持有相比，换仓方案的净收益变化{float(chosen['相对原持仓']):+.3f}，相对退出{float(chosen['相对退出']):+.3f} USDT，最大回撤变动{float(chosen['回撤变化']):+.4f}个百分点。"
    lesson = "行情回升使原空头亏损时，先分别检验换仓后的相对价格、退出后的净方向风险，以及按顺序平仓再开仓的可成交成本。"
    if results["accepted"] is not None:
        if not results["direction"]:
            lesson += "本次相对行情没有延续，保留追涨后价格转向的反例。"
        elif not results["accepted"]:
            lesson += "相对强弱判断符合，但换仓未同时改善两项收益和回撤。"
        else:
            lesson += "本次换仓同时改善两项收益且回撤未增加，后续按相同风险条件复核。"
    return dict(
        end=t,
        evidence=files,
        items=[
            dict(
                id=f"short-substitute-{TIME}",
                begin=TIME,
                cut=source["observed"] // 1000,
                kind="盘中观察后预先登记的换仓对照",
                issue=source["issued_ms"],
                issuance="登记弱势空头的处置动作，再核对平仓和开仓的盘口先后",
                issuance_sha=SIGNATURE,
                asset=source["source"],
                subject="亏损空头与同方向替代合约的比较",
                reason=source["basis"],
                action=source["primary"],
                risk=source["opposite"],
                check=source["check"],
                result=state,
                value=float(chosen["相对原持仓"]),
                judgement=results["direction"],
                revision=stage + "，" + relative + "，" + state,
                after=story,
                lesson=lesson,
                other=records,
                transfer=source["idea"],
                limit="首次已知盘中亏损后做出判断。换仓前后两个合约的可成交金额存在数量步长差异。",
            )
        ],
    )


def main(t):
    archive(f"sell-revision-{t}", entry(t), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
