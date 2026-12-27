from __future__ import annotations
from tempfile import TemporaryDirectory
import sys, csv, math
from pathlib import Path
from copy import deepcopy
import numpy as np
from sim.paper import new_account, record_hour
from sim.basket import utc
from sim.attribution import midpoint
from sim.group_ledger import read, frozen, advance, verify
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from neutral_core import rebalance_targets
from minute_table import OUT

RULE = "5d292001ff1c0234f18ddb8d22f80fdbac2e1c952d28a60c6401018a778f9eb2"
FAMILIES = ("positions-6h", "relative-ratio-buffer")
from live_inputs import HOME as RECEIPTS
from sim.live_table import write

BOOK = Path("evaluations/live/forward")
REPORT = BOOK.parent / "forward-desk" / "neutrality"
NAMES = ["按原规则交易", "同比例缩减较大一侧", "优先保留已有持仓", "同方向按原分数递补", "同方向按交易量递补"]


def main(stop):
    manifest = read(BOOK / "trial.json")
    assert digest(OUT / "neutral-cap.json") == RULE
    start = manifest["start"]
    assert verify(BOOK)["through"] >= stop and start <= stop <= manifest["end"]
    length = (stop - start) // 3600
    trades = []
    drivers = []
    summary = []
    for uid in FAMILIES:
        sample = read(BOOK / uid / "model.json")
        official = read(BOOK / uid / "paper.json")
        symbols = manifest["symbols"]
        for mode in range(5):
            state = new_account(sample, manifest["versions"][uid], start)
            with TemporaryDirectory() as path:
                for t in range(start, stop + 1, 3600):
                    folder = BOOK / "events" / str(t)
                    market = read(folder / "market.json")
                    terminal = t == stop and stop > start
                    charges = decision = None
                    if not terminal:
                        original = read(folder / "decision.json")
                        charges = read(folder / "funding.json")
                        decision = deepcopy(original)
                        instruction = decision["targets"][uid]
                        if instruction["due"]:
                            preview = deepcopy(state)
                            record_hour(preview, t, market["quotes"], books=market["before"])
                            holdings = np.array(
                                [state["positions"][s]["qty"] * market["quotes"][s][0] for s in symbols]
                            )
                            capital = (
                                min(
                                    state["capital"],
                                    state["capital"] + math.fsum(preview["mark"]["nav"].values()),
                                )
                                * 0.98
                            )
                            assert capital > 0 and not instruction["reinvest"]
                            weights = np.array([instruction["weights"][s] for s in symbols])
                            turnover = np.array([instruction["volume"][s] for s in symbols])
                            src = RECEIPTS / str(t)
                            assert digest(src / "issued.json") == instruction["source"] and read(
                                src / "issued.json"
                            )["sha256"]["factors.csv"] == digest(src / "factors.csv")
                            with (src / "factors.csv").open(encoding="utf-8-sig") as f:
                                table = list(csv.reader(f))[1:]
                            assert [q[2] for q in table] == symbols
                            scores = np.array([math.log(float(q[9]) / float(q[10])) for q in table])
                            target, before, after = rebalance_targets(
                                weights,
                                holdings,
                                turnover,
                                np.ones(len(weights), bool),
                                scores,
                                capital,
                                mode,
                            )
                            instruction["weights"] = dict(zip(symbols, target.tolist()))
                            for i, s in enumerate(symbols):
                                if target[i] == 0 and weights[i] == 0:
                                    continue
                                trades.append(
                                    [
                                        uid,
                                        NAMES[mode],
                                        utc(t),
                                        s,
                                        weights[i],
                                        target[i],
                                        turnover[i] * 0.0025,
                                        capital,
                                        before,
                                        after,
                                    ]
                                )
                    advance(state, Path(path), uid, decision, market, charges, terminal)
                    if not terminal:
                        q = {
                            s: pos["qty"] * midpoint(market["entries"][s]["book"])
                            for s, pos in state["positions"].items()
                        }
                        drivers.append(
                            [
                                uid,
                                NAMES[mode],
                                utc(t),
                                math.fsum(q.values()),
                                math.fsum(abs(v) for v in q.values()),
                            ]
                        )
            assert not state["invalid"] and len(state["hours"]) == length
            if mode == 0:
                matching = [
                    x for x in official["trades"] if x["ts"] < (stop if length else start + 3600) * 1000
                ]
                assert len(matching) == len(state["trades"])
                for orig, replayed in zip(matching, state["trades"], strict=True):
                    assert orig["symbol"] == replayed["symbol"] and orig["ts"] == replayed["ts"]
                    for field in ("quantity", "price", "fee"):
                        assert math.isclose(orig[field], replayed[field], abs_tol=1.0e-7)
                for actual, trial in zip(official["hours"][:length], state["hours"], strict=True):
                    for s in symbols:
                        assert math.isclose(actual["pnl"][s], trial["pnl"][s], abs_tol=1.0e-7)
            gains = np.array([math.fsum(row["pnl"].values()) for row in state["hours"]])
            total = math.fsum(gains)
            path = 10000.0 + np.r_[0.0, gains.cumsum()]
            dd = max(1.0 - path / np.maximum.accumulate(path)) * 100.0
            if mode == 0:
                reference = total
            summary.append(
                [
                    uid,
                    NAMES[mode],
                    length,
                    total,
                    total - reference,
                    total / length if length else None,
                    dd,
                    len(state["trades"]),
                    math.fsum(x["fee"] for x in state["trades"]),
                    math.fsum(math.fsum(r["amounts"].values()) for r in state["charges"]),
                ]
            )
    where = REPORT / str(stop)
    where.mkdir(parents=True, exist_ok=True)
    files = {}
    for label, cols, values in [
        (
            "summary",
            "账户 调整方式 小时 净收益 相对原版 每小时净收益 最大回撤 成交笔数 手续费 资金费支出",
            summary,
        ),
        ("targets", "账户 调整方式 时间 合约 原比重 调整比重 成交上限 资金上限 偏差 修订后偏差", trades),
        ("exposure", "账户 调整方式 时间 成交完毕净敞口 总名义持仓", drivers),
    ]:
        file = where / (label + ".csv")
        write(
            file,
            cols.split(),
            [
                [round(float(x), 8) if isinstance(x, (float, np.floating)) else x for x in row]
                for row in values
            ],
        )
        files[file.name] = digest(file)
    frozen(
        where / "evidence.json",
        dict(
            rule=RULE,
            through=stop,
            files=files,
            source=digest(BOOK / "trial.json"),
            study="首次建仓后登记的独立反事实回放",
        ),
    )
    print(utc(stop), length, len(summary))
    print([(r[1], round(r[3], 4), round(r[4], 4)) for r in summary[:5]])
    print([(r[1], round(r[3], 4), round(r[4], 4)) for r in drivers[:5]])


if __name__ == "__main__":
    main(int(sys.argv[1]))
