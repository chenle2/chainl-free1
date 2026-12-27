from pathlib import Path
import time, json, csv, shutil
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from sim.cards import load_cards
from microstructure.watch import atomic_json

BASE = Path("evaluations/settled/factor-study/iteration/weekday")
HOME = Path("knowledge/cards/market_reviews")
SET = ("极速上涨", "极速下跌")
RULE = "方向冲突停用"
ORIGINAL = "195cd76574074caed7ea55aaea09a96e5905e8d2d3106ebbe11851813fcda574"


def rows(name):
    with (BASE / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    older = HOME / "history" / ORIGINAL
    if not older.exists():
        assert digest(HOME / "cases.csv") == ORIGINAL
        older.mkdir(parents=True)
        for name in ("cases.csv", "index.json", *[s + ".jsonl" for s in SET]):
            shutil.copyfile(HOME / name, older / name)
    assert digest(older / "cases.csv") == ORIGINAL
    evidence = {r["阶段"]: r for r in rows("conflict-results.csv") if r["方案"] == RULE}
    controls = {r["分组月数"]: r for r in rows("feature-confidence.csv") if r["规则"] == RULE}
    oldindex = read(older / "index.json")
    stamp = BASE / "card-recheck.json"
    if not stamp.is_file():
        frozen(
            stamp,
            dict(
                ms=time.time_ns() // 1000000,
                original=ORIGINAL,
                files={
                    name: digest(BASE / name) for name in ["conflict-results.csv", "feature-confidence.csv"]
                },
            ),
        )
    release = read(stamp)
    assert release["original"] == ORIGINAL and release["ms"] > oldindex["available_ms"]
    assert all(digest(BASE / name) == checksum for name, checksum in release["files"].items())
    delta = float(evidence["三年"]["相对基础"])
    earlier = float(evidence["先行年份"]["相对基础"])
    removed = float(evidence["三年"]["两日贡献归零后增量"])
    note = (
        f"发生冲突的合约沿用原始动量与资金费评分，其余合约才加入大户与全体账户比值。"
        f"每月本金重置为一万 USDT，2024 年至 2026 年 12 月 24 日，48 个启动时点平均每小时增量 {delta:+.4f} USDT。"
        f"两次事件日增量归零后为 {removed:+.4f} USDT。"
    )
    contrast = (
        f"2023 年该规则平均每小时变化 {earlier:+.4f} USDT。"
        f"这两个事件参与了规则设计。按三个月分组重抽样，校正本轮 {controls['3']['策略数量']} 种选币变体的单侧 p 值为 {float(controls['3']['联合检验']):.4f}。仅作为研究候选，继续按独立行情检查。"
    )
    with (older / "cases.csv").open(encoding="utf-8-sig") as f:
        raw = list(csv.reader(f))
    for title in SET:
        card = load_cards(title, directory=older)[0]
        prior = card["meta"]["available_ms"]
        card["meta"].update(version=2, available_ms=release["ms"])
        card["versions"] = [
            dict(at=prior, reason="独立重演单次决策", source=ORIGINAL),
            dict(at=release["ms"], reason="加入分期回放、反例及重复筛选校正", source=release["files"]),
        ]
        card.update(transfer=note, counterexample=contrast, method=RULE)
        dest = HOME / (title + ".jsonl")
        temp = dest.with_suffix(".updated")
        temp.write_text(
            json.dumps(card, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        temp.replace(dest)
        assert load_cards(title, directory=HOME) == [card]
    write(
        HOME / "cases.csv",
        [*raw[0], "同类场景验证", "反例与限制", "版本"],
        [[*v, note, contrast, 2] for v in raw[1:]],
    )
    atomic_json(
        HOME / "index.json",
        dict(
            oldindex,
            available_ms=release["ms"],
            history=ORIGINAL,
            version=2,
            response=evidence,
            checks=controls,
        ),
    )
    print(digest(HOME / "cases.csv"), digest(HOME / "index.json"))


if __name__ == "__main__":
    main()
