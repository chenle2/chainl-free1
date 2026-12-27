import csv, shutil, time, json, math, sys
from sim.cards import load_cards
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.live_table import write
from microstructure.watch import atomic_json
from archive_activity import BASE, HOME, CYCLE


def evidence(stage):
    if stage == "regime":
        with (BASE / "regime.csv").open(encoding="utf-8-sig") as src:
            all_rows = {(r[2], r[3]): r for r in list(csv.reader(src))[1:] if int(r[4]) == 34896}
        ref = all_rows["所有事件", "常规"]
        bear = all_rows["同向下跌", "常规"]
        high = all_rows["同向下跌", "加成本"]
        assert len(all_rows) == 6 and float(bear[7]) < float(ref[7]) < 0
        fields = [
            "regime-rule.json",
            "regime.csv",
            "regime-parts.csv",
            "regime-paths.csv",
            "../../event_regime.py",
        ]
        report = (
            f"进一步从空仓开始，对 2023 年至 2026 年 12 月 24 日同类事件每次新开约 500 USDT 空头并持有六小时。"
            f"{ref[5]} 次共获得价格收益 {float(ref[12]):.2f} USDT，交易费用 {float(ref[13]):.2f} USDT，资金费收支 {float(ref[14]):+.2f} USDT，净收益 {float(ref[7]):+.2f} USDT。"
            f"仅在 BTC 和组内合约中位数近两周收益同时为负时入场，{bear[5]} 次共 {float(bear[7]):+.2f} USDT，增加成本时为 {float(high[7]):+.2f} USDT。"
            "已有空头继续持有可节省往返交易成本。空仓时仅凭这些条件新开仓，在这段历史中仍然亏损。"
        )
        return fields, report, "区分继续持有空头与新开仓，检验共同市场走势", 12
    if stage == "six":
        ref = "counterfactual-1798333200.json"
        raw = read(BASE / ref)
        assert raw["signal"] == 1798311600 and raw["through"] - raw["signal"] == 21600
        orig = raw["choices"]["scheduled"]
        select = raw["choices"]["focus"]
        diff = select["delta"]
        assert math.isclose(select["net"] - orig["net"], diff, abs_tol=1e-6)
        message = (
            f"补充六小时结算至 UTC 2026 年 12 月 27 日 01 时，原计划净收益 {orig['net']:+.3f} USDT，"
            f"首轮只平一半 EVAA 空头并保持其余数量的净收益 {select['net']:+.3f} USDT，相对原计划 {diff:+.3f} USDT。"
            "期末按可平仓净值比较。"
        )
        return [ref], message, "补入原案例的六小时结果", 9
    raise ValueError("未知修订")


def main(stage):
    fields, note, reason, col = evidence(stage)
    event = BASE / f"archive-{stage}.json"
    sources = {k: digest(BASE / k) for k in fields}
    if not event.exists():
        frozen(event, dict(key=digest(HOME / "cases.csv"), at=time.time_ns() // 1000000, sources=sources))
    stamp = read(event)
    assert stamp["sources"] == sources
    prior = stamp["key"]
    older = HOME / "history" / prior
    if not (older / "index.json").exists():
        assert digest(HOME / "cases.csv") == prior
        older.mkdir(exist_ok=True, parents=True)
        for f in [HOME / "cases.csv", *HOME.glob("*.jsonl"), HOME / "index.json"]:
            shutil.copyfile(f, older / f.name)
    earlier = read(older / "index.json")
    if digest(HOME / "cases.csv") != prior:
        current = read(HOME / "index.json")
        assert current["history"] == prior and current["available_ms"] == stamp["at"]
    assert digest(older / "cases.csv") == prior and stamp["at"] > earlier["available_ms"]
    listing = load_cards(CYCLE, directory=older)
    (card,) = [r for r in listing if r["card_id"] == "activity-1798311600"]
    card["versions"].append(dict(at=stamp["at"], reason=reason, source=sources))
    meta = card["meta"]
    meta["version"] += 1
    meta["available_ms"] = stamp["at"]
    meta["evidence"].update(sources)
    if stage == "regime":
        card["transfer"] += note
    else:
        card["after"] += note
        meta["end_time"] = 1798333200
        card["six_hours"] = read(BASE / fields[0])["choices"]
    with (older / "cases.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.reader(f))
    (row,) = [r for r in records if r[0] == card["card_id"]]
    row[col] += note
    row[-1] = meta["version"]
    file = HOME / (CYCLE + ".jsonl")
    staged = file.with_suffix(".pending")
    staged.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n" for r in listing)
    )
    staged.replace(file)
    assert load_cards(CYCLE, directory=HOME) == listing
    write(HOME / "cases.csv", records[0], records[1:])
    atomic_json(
        HOME / "index.json",
        dict(
            earlier,
            history=prior,
            version=earlier["version"] + 1,
            available_ms=stamp["at"],
            activity={**earlier["activity"], **sources},
        ),
    )
    print(digest(HOME / "cases.csv"), digest(HOME / "index.json"), digest(file), meta["version"])


if __name__ == "__main__":
    main(sys.argv[1])
