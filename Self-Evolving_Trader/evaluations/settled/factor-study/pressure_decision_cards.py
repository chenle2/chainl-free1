from __future__ import annotations
from pathlib import Path
import csv
import math
import time
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.attribution import account
from sim.basket import utc
from sim.rate_audit import write_csv

LIVE = Path("evaluations/live")
FRONT = LIVE / "pressure-extension"
PRIMARY = LIVE / "pressure"
STUDY = Path("evaluations/settled/factor-study")
OBS = STUDY / "observations"
ROOT = LIVE / "decision-reviews"
PROOF = "cbfbfdf5cc806694bc19174039c8d250dbe42cd18206922b444d1be9aa6446a5"
START = 1798387200
STOP = 1798426800
BASES = [("9", "1", "10", 1), ("33", "3", "34", 3), ("57", "5", "58", 5)]


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def inputs(t):
    assert START <= t < STOP and digest(FRONT / "trial.json") == PROOF
    folder = FRONT / "events" / str(t)
    witness = read(FRONT / "witness" / f"{t}.json")
    assert witness["received"] < t * 1000 and witness["decision"] == digest(folder / "decision.json")
    summary = read(folder / "inputs.json")
    assert digest(folder / "inputs.json") == read(folder / "decision.json")["inputs"]
    assert summary["boundary"] == t and summary["cutoff"] == t - 3600
    evidence = OBS / str(t) / "factors.csv"
    assert digest(evidence) == read(OBS / str(t) / "issued.json")["sha256"]["factors.csv"]
    observed = {r[2]: r for r in table(evidence)}
    tape = FRONT / "observations" / str(t)
    assert summary["cash"] == digest(tape / "observed.json")
    return summary, observed, tape, witness


def prepare(t):
    summary, records, tape, witness = inputs(t)
    folder = ROOT / "before" / str(t)
    memo = folder / "card.json"
    if memo.exists():
        assert read(memo)["issued"] < t * 1000
        return
    written = []
    views = []
    symbol_flow = {}
    for sym in summary["symbols"]:
        obj = read(tape / f"{sym}.json")
        active = None
        if obj["available"]:
            data = obj["klines"][-24:]
            active = 2 * math.fsum(float(q[10]) for q in data) / math.fsum(float(q[7]) for q in data) - 1.0
        series = read(OBS / str(t) / f"{sym}.json")
        data = series["klines"][-24:]
        derivative = 2 * math.fsum(float(q[9]) for q in data) / math.fsum(float(q[5]) for q in data) - 1.0
        symbol_flow[sym] = (derivative, active)
    for actual, old, balanced, parent in BASES:
        record = summary["equations"][str(parent)]
        turn = []
        for j, symbol in enumerate(summary["symbols"]):
            planned = summary["targets"][old][symbol]
            adopted = summary["targets"][actual][symbol]
            equal = summary["targets"][balanced][symbol]
            if abs(planned) < 1.0e-9:
                continue
            side = int(np.sign(planned))
            score = summary["rank"][j] * side
            missing = record["blocked"][j]
            assert (abs(adopted) < 1.0e-9) == missing
            first = record["since"][j]
            if first == t:
                assert missing == (score < -0.75)
            cash = symbol_flow[symbol][1]
            futures = symbol_flow[symbol][0]
            pressure = cash is not None and side * futures < -0.05 and side * cash < -0.05
            row = records[symbol]
            change = float(row[11]) * 0.01
            interest = float(row[6]) * 0.01
            counter = []
            if score > 0.5:
                counter.append("持仓相对支持")
            if side * change > 0.01:
                counter.append("近六小时顺势")
            if cash is not None and min(cash * side, futures * side) > 0.025:
                counter.append("两市场主动成交同向")
            risk = []
            if score < -0.75:
                risk.append("头部持仓与账户偏离")
            if pressure:
                risk.append("两市场主动成交反向")
            if side * change < -0.01 and interest > 0.01:
                risk.append("逆向价格变化伴随增仓")
            note = "按原计划建仓或持有"
            if missing:
                note = "取消该方向的目标仓位" if first == t else "保留本轮跳过条件"
            elif pressure:
                note = "原版保留，记录新增量差条件的反例"
            written.append(
                [
                    t,
                    actual,
                    old,
                    balanced,
                    symbol,
                    first,
                    planned,
                    adopted,
                    equal,
                    score,
                    change,
                    interest,
                    futures,
                    cash,
                    int(pressure),
                    int(missing),
                    note,
                    "、".join(counter),
                    "、".join(risk),
                ]
            )
            if missing:
                turn.append([symbol, planned])
        views.append([actual, turn])
    assert time.time() < t
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / "signals.csv"
    write_csv(
        f,
        "决定 方案 原版 减仓对照 合约 首次方向 原权重 实施权重 对照权重 方向持仓分 价格六小时 持仓日变动 合约主动量差 现货主动量差 成交共振 措施触发 行动 继续持有证据 降低仓位证据".split(),
        written,
    )
    now = time.time_ns() // 1000000
    assert witness["received"] <= now < t * 1000
    frozen(
        memo,
        dict(
            issued=now,
            boundary=t,
            expiry=t + 21600,
            last=min(STOP, t + 21600),
            locked=PROOF,
            decision=witness["decision"],
            weights=digest(f),
            code=digest(Path(__file__)),
            actions=views,
            claim="只根据当时的头部持仓与账户之比选择性减仓，预计对照后六小时的单位时间净收益提高。对照按相同方向总额分散减仓。",
            counter="若主动反向的市场开始顺势、回避的合约上涨或分散减仓有同等收益，需更新解释。持仓没有发生改变的建议不计增益。",
            measure="六小时为主，第一和第三小时仅记录路径变化。到期前遇到统一截止的按剩余小时记录，单列未成熟结果。",
        ),
    )
    print("预先记录", utc(t), views, len(written))


def assess(t):
    assert START <= t <= STOP
    assert read(FRONT / "status.json")["through"] >= t
    rows = []
    specific = []
    for v in range(START, t, 3600):
        if (t - v) // 3600 not in (1, 3, 6) and not (t == STOP and t - v < 6 * 3600):
            continue
        origin = ROOT / "before" / str(v)
        if not (origin / "card.json").exists():
            continue
        card = read(origin / "card.json")
        assert card["issued"] < 1000 * v and card["weights"] == digest(origin / "signals.csv")
        phase = (v - START) // 3600 % 6
        opening = read(PRIMARY / "depth" / f"{v}.json")
        closing = read(PRIMARY / "depth" / f"{t}.json")
        duration = (t - v) // 3600
        signals = table(origin / "signals.csv")
        for actual, old, balanced, parent in BASES:
            for reinvest in (0, 1):
                wallet = []
                for who in (actual, old, balanced):
                    home = FRONT / f"s{who}-r{reinvest}-p{phase}"
                    state = read(home / "paper.json")
                    details, total = account(home, state, v, t, opening, closing)
                    assert total.missing == 0
                    wallet.append((details, total))
                experiment, prior, matched = wallet
                target_names = {q[4] for q in signals if q[1] == actual and int(q[15]) == 1}
                avoided = math.fsum(experiment[0][name].net - prior[0][name].net for name in target_names)
                diff = experiment[1].net - prior[1].net
                equal = experiment[1].net - matched[1].net
                exposure = (experiment[1].price_pnl + experiment[1].spread) - (
                    prior[1].price_pnl + prior[1].spread
                )
                delta = [
                    exposure,
                    *[
                        getattr(prior[1], k) - getattr(experiment[1], k)
                        for k in ("spread", "fee", "funding", "reserve")
                    ],
                ]
                assert abs(math.fsum(delta) - diff) < 1e-6
                rows.append(
                    [
                        v,
                        t,
                        duration,
                        int(duration == 6),
                        actual,
                        reinvest,
                        len(target_names),
                        experiment[1].net,
                        prior[1].net,
                        matched[1].net,
                        diff,
                        equal,
                        avoided,
                        diff - avoided,
                        *delta,
                    ]
                )
                for name in experiment[0]:
                    item = experiment[0][name]
                    first = prior[0][name]
                    if max(abs(item.net), abs(first.net)) < 1.0e-8 and name not in target_names:
                        continue
                    specific.append(
                        [
                            v,
                            t,
                            duration,
                            actual,
                            reinvest,
                            name,
                            int(name in target_names),
                            item.net,
                            first.net,
                            item.net - first.net,
                            item.price_pnl + item.spread,
                            -item.spread,
                            -item.fee,
                            -item.funding,
                            -item.reserve,
                        ]
                    )
    out = ROOT / "outcomes" / str(t)
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for title, header, records in [
        (
            "review",
            "起始 截止 持续小时 到期 版本 复投 拒绝数 实验净收益 原版净收益 分散净收益 直接增量 同额差异 拒绝合约贡献 其余贡献 行情损益差 价差滑点差 手续费差 资金费差 预计退出成本差",
            rows,
        ),
        (
            "symbols",
            "起始 截止 持续小时 版本 复投 合约 是否拒绝 试验 原版 增量 价格 价差滑点 手续费 资金费 预计退出成本",
            specific,
        ),
    ]:
        file = out / (title + ".csv")
        write_csv(file, header.split(), records)
        files[file.name] = digest(file)
    frozen(
        out / "validation.json",
        dict(
            code=digest(Path(__file__)),
            cohort=PROOF,
            profile=digest(FRONT / "status.json"),
            results=files,
            through=t,
        ),
    )
    print(
        utc(t),
        [[r[2], r[4], r[6], round(r[10], 4), round(r[11], 4)] for r in rows if r[4] == "33" and not r[5]],
    )


if __name__ == "__main__":
    (prepare if sys.argv[1] == "prepare" else assess)(int(sys.argv[2]))
