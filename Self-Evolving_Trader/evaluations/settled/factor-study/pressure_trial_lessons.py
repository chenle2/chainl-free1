from __future__ import annotations
from pathlib import Path
import time
import csv
import sys
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.basket import utc, timestamp
from sim.rate_audit import write_csv
from pressure_audit import HOME
from pressure_forward_market import FIRST, END, NAMES, ROOT as PORTFOLIO
from pressure_forward_tilt import ROOT as TURNOVER

KEY = "e927c37b5c3fdc7dacf66b8c787d25d68f61f4688e829972df745690fa77d69d"
PLAN = HOME / "applications-63.json"
DIR = HOME / "applications-63"
ROOT = Path("evaluations/live/holding-reviews")


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        headings = next(reader)
        if headings.count("延迟") == 2:
            headings[headings.index("延迟", 3)] = "成交时点贡献"
        assert len(set(headings)) == len(headings)
        return [dict(zip(headings, r, strict=True)) for r in reader]


def grade(folder):
    source = HOME / folder
    page = read(source / "proof.json")
    assert digest(source / "paths.csv") == page["files"]["paths.csv"]
    return rows(source / "paths.csv")


def lookup(source, base, code, capital):
    picked = [
        x
        for x in source
        if int(x["方案"]) == base
        and float(x["参与率"]) == 0.01
        and int(x["复投"]) == capital
        and x["高成本"] == "0"
        and x["递补"] == "0"
        and int(x["措施"]) == code
    ]
    assert len(picked) == 4
    return float(np.mean([float(x["每小时"]) for x in picked]))


def item(key, period, context, assumption, action, challenge, objection, status, decision, results):
    return dict(
        id=key,
        versions=period,
        observed=context,
        assumption=assumption,
        action=action,
        comparison=challenge,
        stop=objection,
        stage=status,
        apply=decision,
        history=results,
    )


def catalogue():
    assert digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    historical = read(PLAN)
    assert historical["issued_ms"] < FIRST * 1000
    draw = grade("crash-49")
    tape = grade("tail-budget-51")
    short = grade("turnover-57")
    state = grade("tilt-condition-61")
    slow = grade("liquidity-time-62")
    events = HOME / "tail-48" / "hours.csv"
    assert digest(events) == read(events.parent / "proof.json")["tables"][events.name]
    (event,) = [
        v
        for v in rows(events)
        if v["方案"] == "36"
        and v["相位"] == "1"
        and v["延迟"] == "180"
        and v["复投"] == "1"
        and int(v["时刻"]) == timestamp("2022-05-11T13:00:00Z")
    ]
    assert float(event["调整差异"]) < -9800.0
    cards = [
        item(
            "急跌后恢复空头数量",
            [47, 48, 49, 51, 52],
            "六小时内可见收盘价从最高位回落至少25%，空头原先数量减少或拟新开仓",
            "价格下跌会缩小空头名义金额，按金额恢复会显著增加合约数量，反弹时风险集中。",
            "已有空头不得增加数量，新开空头金额限制为可用预算5%。每整点用原始市场数据复查。",
            "原仓位规则、全禁新增、部分限制反弹损失",
            "若规则未改变数量，不计增益。若其他年份侵蚀收益且风险未降低，不采用。",
            "模拟观察",
            "53-8",
            dict(
                at=int(event["时刻"]),
                before=float(event["原持仓"]),
                after=float(event["成交后持仓"]),
                direct=float(event["调整差异"]),
                baseline=lookup(draw, 36, 0, 1),
                block=lookup(draw, 36, 1, 1),
                limited=lookup(tape, 36, 8, 1),
            ),
        ),
        item(
            "持仓量与当日成交量",
            [54, 55, 57, 58, 59],
            "最近一天合约成交量相对未平仓量较高，可见合约不少于16个",
            "同等空头总额下，市场成交更活跃的合约可能更易实现趋势收益。",
            "空头侧按成交量与未平仓量的对数比重新分配目标，强度0.25，另设0.75探索组。",
            "同合约保持旧权重及同月随机对应",
            "真实成交不变时不计增益。收益集中于单日、单一延迟或单一合约时维持验证状态。",
            "模拟观察",
            "60",
            dict(
                fixed=[lookup(short, 56, c, 0) for c in [0, 2, 47]],
                growth=[lookup(short, 56, c, 1) for c in [0, 2, 47]],
            ),
        ),
        item(
            "普涨时停用调权",
            [59, 61],
            "前一日上涨的合约占比至少七成",
            "历史平仓按开仓状态分组后，普涨期开出的空头贡献下降。原因可能与调权相关。",
            "在首次调仓时排除本次连续方向，或每次遇到普涨暂停调权。",
            "不停用调权",
            "若两种停用方式均未改善全期净收益，不因平仓后分类修改下一次调仓。",
            "停用",
            "无",
            dict(
                growth=[lookup(state, 56, c, 1) for c in [2, 6, 4]],
                fixed=[lookup(state, 56, c, 0) for c in [2, 6, 4]],
            ),
        ),
        item(
            "持仓周转变化替代水平",
            [57, 62],
            "过去24小时均具备可见的持仓与成交历史",
            "近期持仓周转水平的变化可能比当前水平更早反映趋势。",
            "用最近值与24小时前的差异替代原有水平。",
            "同一可用范围内比较近期值、滞后值、差分",
            "若差分导致费用增加且净收益低于原水平，不据此调整。",
            "停用",
            "无",
            dict(
                growth=[lookup(slow, 56, c, 1) for c in [16, 18, 20]],
                fixed=[lookup(slow, 56, c, 0) for c in [16, 18, 20]],
            ),
        ),
    ]
    assert all(c["history"]["growth"][0] > max(c["history"]["growth"][1:]) for c in cards[2:])
    receipt = DIR / "cards.json"
    frozen(
        receipt,
        dict(
            type="历史复核",
            configuration=KEY,
            issued=historical["issued_ms"],
            market_end=timestamp("2026-12-25"),
            sources=historical["inputs"],
            entries=cards,
        ),
    )
    out = DIR / "cards.csv"
    write_csv(
        out,
        "经验 版本 触发条件 假设 行为 对照 反例与停用条件 结论 前向版本".split(),
        [
            [
                c["id"],
                "/".join(map(str, c["versions"])),
                c["observed"],
                c["assumption"],
                c["action"],
                c["comparison"],
                c["stop"],
                c["stage"],
                c["apply"],
            ]
            for c in cards
        ],
    )
    frozen(
        DIR / "proof.json",
        dict(cards=digest(receipt), table=digest(out), code=digest(Path(__file__)), registration=KEY),
    )
    print(len(cards), digest(receipt))


def verified():
    proof = read(DIR / "proof.json")
    assert proof["registration"] == digest(PLAN) == KEY and proof["code"] == digest(Path(__file__))
    assert proof["cards"] == digest(DIR / "cards.json") and proof["table"] == digest(DIR / "cards.csv")
    return proof["cards"]


def pre(t):
    stored = verified()
    assert FIRST <= t < END and t % 3600 == 0
    data = []
    for folder in (PORTFOLIO, TURNOVER):
        source = folder / "plans" / f"{t}.json"
        receipt = read(folder / "witness" / f"{t}.json")
        assert receipt["plan"] == digest(source)
        data.append((read(source), digest(source)))
    (portfolio, p), (turnover, q) = data
    names = [s for s, on in zip(NAMES, portfolio["safety"]["8"]["flag"], strict=True) if on]
    adjustments = {}
    for number, config in turnover["targets"].items():
        x = np.array(config)
        delta = x[1:] - x[:1]
        assert np.all(np.abs(delta.sum(1)) < 1.0e-8)
        adjustments[number] = [
            {name: float(v) for name, v in zip(NAMES, row, strict=True) if abs(v) > 1e-9} for row in delta
        ]
    market = portfolio["data"]["prices"]
    breadth = float(np.mean(np.array(market[-1]) > np.array(market[-25])))
    file = ROOT / "prior" / f"{t}.json"
    cards = read(DIR / "cards.json")["entries"]
    enabled = [r["id"] for r in cards if r["stage"] == "模拟观察"]
    deferred = [r["id"] for r in cards if r["stage"] == "停用"]
    if not file.exists():
        now = time.time_ns() // 1000000
        assert turnover["issued"] <= now < t * 1000
        frozen(
            file,
            dict(
                time=t,
                observed=t - 3600,
                issued=now,
                first=p,
                second=q,
                cards=stored,
                active=enabled,
                rejected=deferred,
                drop=names,
                shift=adjustments,
                breadth=breadth,
                reconsider=breadth >= 0.7,
                review=t + 3600,
                expiry=min(t + 6 * 3600, END),
                rule="调仓仅由事先登记的权重与防护规则执行，停用项不修改当前计划。",
            ),
        )
    prior = read(file)
    assert (
        prior["first"] == p
        and prior["second"] == q
        and prior["cards"] == stored
        and prior["issued"] < 1000 * t
    )
    print("经验复核", utc(t), names, breadth, [len(a) for a in adjustments["56"]])


def outcome(t):
    assert FIRST < t <= END
    base = ROOT / "prior" / f"{t - 3600}.json"
    previous = read(base)
    assert previous["issued"] < (t - 3600) * 1000 and previous["cards"] == verified()
    contributions = []
    references = []
    for kind, folder in [(53, PORTFOLIO), (60, TURNOVER)]:
        home = folder / "outcomes" / str(t)
        ref = read(home / "report.json")
        assert (
            ref["through"] == t
            and digest(home / "hours.csv") == (ref["files"] if kind == 53 else ref["tables"])["hours.csv"]
        )
        references.append(digest(home / "report.json"))
        values = rows(home / "hours.csv")
        if kind == 53:
            cash = {(r["整点"], r["账户"]): r for r in values}
            for r in values:
                if r["防护"] != "8" or r["整点"] != str(t - 3600):
                    continue
                other = cash[r["整点"], r["账户"].replace("-8-", "-0-")]
                contributions.append(
                    [
                        t,
                        kind,
                        r["账户"],
                        r["防护"],
                        int(r["防护改变"]),
                        float(r["净收益"]) - float(other["净收益"]),
                        float(r["期末"]) - float(other["期末"]),
                    ]
                )
        else:
            cash = {(r["时刻"], r["账户"]): r for r in values if float(r["强度"]) == 0.0}
            for r in values:
                if float(r["强度"]) == 0.0 or r["时刻"] != str(t - 3600):
                    continue
                other = cash[r["时刻"], r["账户"]]
                contributions.append(
                    [
                        t,
                        kind,
                        r["账户"],
                        r["强度"],
                        int(r["成交变化"]),
                        float(r["本小时"]) - float(other["本小时"]),
                        float(r["相对累计"]),
                    ]
                )
    assert len(contributions) == 48
    place = ROOT / "results" / str(t)
    place.mkdir(exist_ok=True, parents=True)
    dest = place / "decisions.csv"
    write_csv(dest, "截止 模拟组 账户 动作 当次变化 当时净收益差 累计差".split(), contributions)
    frozen(
        place / "proof.json", dict(reviewed=t, decision=digest(base), records=digest(dest), inputs=references)
    )
    print("经验跟踪", utc(t), len(contributions), sum(c[4] > 0 for c in contributions))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        catalogue()
    elif sys.argv[1] == "pre":
        pre(int(sys.argv[2]))
    elif sys.argv[1] == "outcome":
        outcome(int(sys.argv[2]))
    else:
        raise ValueError()
