from __future__ import annotations
import sys
import math
from pathlib import Path
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.attribution import midpoint
from gain_trial import SEAL
from winner_flow import verify_rule, OUTPUT
from gain_proposal import FILE, DIR, SPEC, KEY, TARGET, BOOK, DESK, verify
from decision_archive import archive, table


def archives():
    folder = SPEC.parent / "winner-follow"
    registry = folder / "verified.json"
    record = read(registry)
    assert not record["failed"] and record["design"] == digest(folder.with_suffix(".json"))
    file = folder / "total.csv"
    slices = folder / "attribution.csv"
    refs = {str(f): digest(f) for f in (registry, file, slices)}
    assert all(refs[str(p)] == record["tables"][p.name] for p in (file, slices))
    values = table(file)
    text = "2023年至2026年12月24日的历史对照以账户初始资金10000及仓位上限5000 USDT计。"
    for tier, term in [("regular", "常规"), ("pressure", "压力")]:
        r = {int(m["版本"]): m for m in values if m["费用"] == tier}
        rate = [float(r[t]["每小时"]) for t in (0, 3, 6)]
        assert rate[0] > max(rate[1:])
        text += f"{term}费用下，维持、双侧定向和加入卖量确认的每小时净收益分别为{rate[0]:.4f}、{rate[1]:.4f}和{rate[2]:.4f} USDT。"
    parts = [r for r in table(slices) if r["费用"] == "regular" and r["版本"] == "3"]
    assert len(parts) == 4
    costs = math.fsum(float(v["成本影响"]) for v in parts)
    net = math.fsum(float(v["净增量"]) for v in parts)
    text += f"常规费用下，双侧定向减仓相对保持原仓，四年每路径平均累计差额{net:+.2f}，其中成交成本影响{costs:+.2f} USDT。"
    return text, refs


def create(stop):
    plan = verify()
    spec = read(SPEC)["design"]
    assert stop in [TARGET + k * 3600 for k in spec["checks"]]
    reference = DESK / f"plans/{TARGET}.json"
    assert plan["issued"] < read(reference)["issued_ms"] < 1000 * TARGET
    refs = {str(p): digest(p) for p in (reference, FILE, SPEC)}
    for at in (TARGET, stop):
        path = DIR / str(at)
        receipt = path / "verification.json"
        proof = read(receipt)
        assert proof["prior"] == SEAL == digest(FILE) and proof["design"] == KEY and proof["through"] == at
        script = Path("evaluations/settled/factor-study/gain_trial.py")
        assert digest(script) == proof["code"]
        refs[str(script)] = digest(script)
        refs[str(receipt)] = digest(receipt)
        refs.update(proof["ledger"])
        for name, sig in proof["tables"].items():
            refs[str(path / name)] = sig
        for when, names in proof["history"].items():
            for name, sig in names.items():
                refs[str(BOOK / "events" / when / name)] = sig
    assert all(digest(Path(p)) == d for p, d in refs.items())
    key = spec["main"]
    original = plan["books"][key]
    asset = original["leader"]
    start = midpoint(read(BOOK / f"events/{TARGET}/market.json")["before"][asset])
    end = midpoint(read(BOOK / f"events/{stop}/market.json")["before"][asset])
    move = 100 * (end / start - 1.0)
    row = next((item for item in table(path / "contrast.csv") if item["账户"] == key), None)
    records = [x for x in table(path / "accounts.csv") if x["账户"] == key]
    segment = "四小时主复核" if proof["complete"] else "首小时观察"
    title = "具备配对结果"
    value = None
    summary = f"按18时生效的减仓决策计算，{segment}期间{asset}中间价变化{move:+.3f}%。"
    if row is None:
        title = "缺少完整成交对照"
        text = "保留各账户已执行的原计划，补齐深度和成交证据后再比较。"
    else:
        value = float(row["双侧对原计划增量"])
        select = float(row["双侧对分散增量"])
        risk = float(row["对原计划回撤差"])
        sold = float(row["单独指定增量"])
        cover = float(row["单独减空增量"])
        same = bool(int(row["有效成交"])) and float(row["多头差距百分比"]) <= 1
        ok = bool(int(row["符合"]))
        title = "符合比较条件" if ok else "未达到比较条件"
        summary += f"单独减持{asset}相对原计划为{sold:+.3f}，单独减空为{cover:+.3f}。两侧同时调整相对维持为{value:+.3f}，相对等额分散为{select:+.3f} USDT，最大回撤相对维持变化{risk:+.4f}个百分点。"
        if not same:
            text = "实际减仓金额不够接近。先确认数量限制对减仓比例的影响，再评价选币。"
        elif value <= 0 and select > 0:
            text = "即使定向减仓优于分散减仓，原计划仍占优。后续复核要保留不操作方案。"
        elif value <= 0:
            text = "盈利集中本身没有提供有效的减仓时点。需另行验证成交方向反转或相对强度下降时再减仓的效果。"
        elif select <= 0:
            text = "缩减风险改善了收益，针对首要盈利合约的收益低于或等于同额分散方案。后续检验按总体仓位和净敞口调整。"
        elif risk > 1.0e-8:
            text = "定向减仓提高了净收益，同时扩大了回撤。核对持仓方向和反弹速度，保留原风险预算。"
        else:
            text = (
                "该次定向减仓在同额对照中占优。独立评估其他合约和其他启动时间，记录错失盈利与后续恢复成本。"
            )
        if not proof["complete"]:
            text += "完整评价时点为22时。"
    confirmation = verify_rule()
    refs[str(OUTPUT)] = digest(OUTPUT)
    refs.update(confirmation["inputs"])
    measurement = confirmation["profiles"][key]
    assert measurement["symbol"] == asset and measurement["active"]
    direct = measurement["decision"]
    assert direct == 0 and measurement["buy_minus_sell_share"] >= 0
    summary += f"18时之前额外登记的成交量条件要求首小时内主动卖量占优。{asset}的主动买量减卖量占总成交量{measurement['buy_minus_sell_share']:+.2%}，该条件下会继续持有。"
    if value is not None:
        summary += f"该条件相对按集中度双侧减仓的变化为{-value:+.3f} USDT。"
    subset = DIR / "step-matching" / str(stop)
    manifest = read(subset / "status.json")
    refs[str(subset / "status.json")] = digest(subset / "status.json")
    assert manifest["original"] == digest(path / "verification.json") and manifest["through"] == stop
    for name, sig in manifest["records"].items():
        assert digest(subset / name) == sig
        refs[str(subset / name)] = sig
    compare = next(entry for entry in table(subset / "checks.csv") if entry["账户"] == key)
    was = float(compare["原偏差百分比"])
    actual = float(compare["修正偏差百分比"])
    extra = float(compare["对修正分散净增量"])
    summary += f"两组的实际减多金额偏差为{was:.3f}%。看到18时的金额差异后，另用17时已知的步长和估价复算相邻数量，偏差为{actual:.3f}%，指定合约相对修正分散方案的净增量为{extra:+.3f} USDT。这项复算单独列示，原检验沿用事前阈值。"
    history, archive_sources = archives()
    refs.update(archive_sources)
    summary += history
    text += "历史模拟中两种干预均降低了全程净收益。盈利集中用于检查风险来源，继续保留原策略作为对照。"
    description = f"16时至17时优先留仓限额5000账户净收益{original['net']:+.3f} USDT。{asset}贡献{original['contribution']:+.3f}，其他合约{original['remainder']:+.3f}。"
    return dict(
        end=stop,
        evidence=refs,
        items=[
            dict(
                id=f"positive-concentration-{TARGET}",
                kind="根据已结算收益登记的后续模拟",
                asset=asset,
                begin=TARGET,
                cut=spec["known"],
                issue=plan["issued"],
                issuance="按已知数量和上一估值盘口固定定向与分散调整的各笔数量",
                issuance_sha=SEAL,
                subject=spec["name"],
                reason=description,
                action=spec["logic"],
                risk=spec["objection"],
                check=spec["judgment"],
                result=segment + "，" + title,
                value=value,
                judgement=bool(move < 0) if row else None,
                revision=segment + "，" + title,
                after=summary,
                lesson=text,
                other=records,
                transfer=spec["hypothesis"],
                limit="同一小时的其他对照共享行情，按一次事件复核。",
            )
        ],
    )


def main(stop):
    archive(f"concentration-{stop}", create(stop), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
