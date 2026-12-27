from __future__ import annotations
from pathlib import Path
import sys
import math
from family_report import ROOT
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.attribution import midpoint
from decision_archive import archive, table, DESK, BOOK
from decision_clock import bjt

RULE = ROOT / "against-shorts.json"
KEY = "19279959fa968f329f838979ae946ef1122ec849a03cea16c51cf038bdcd3113"
FOLDER = DESK / "continuous-review"
FIRST = 1798365600


def setup():
    control = read(RULE)
    assert (
        digest(RULE) == KEY
        and control["design"]["at"] == FIRST
        and all(digest(Path(p)) == v for p, v in control["sources"].items())
    )
    signed = read(FOLDER / f"issued/{FIRST}.json")
    original = read(DESK / f"plans/{FIRST}.json")
    assert signed["published"] <= control["issued_ms"] < 1000 * FIRST
    assert original["issued_ms"] <= signed["published"] and signed["source"] == digest(
        DESK / f"plans/{FIRST}.json"
    )
    scenarios = {(r["account"], r["version"]): r for r in signed["decisions"]}
    active = [n for (n, arm), v in scenarios.items() if arm == 1 and v["action"] == "half"]
    assert len(scenarios) == 90 and len(active) == 10
    assert all(not scenarios[n, 2]["prior"] and scenarios[n, 2]["action"] == "half" for n in active)
    symbols = {x: sorted((s, q) for s, q in scenarios[x, 0]["before"].items() if q != 0) for x in active}
    distinct = len({tuple(data) for data in symbols.values()})
    same = [k for k in active if scenarios[k, 0]["before"] == scenarios[k, 1]["before"]]
    lead = control["design"]["primary"]
    assert lead in same and control["design"]["companion"] in active
    return control, scenarios, original, active, distinct, same


def review_time(t, name):
    cost = DESK / "quote-confirmation" / str(t)
    series = FOLDER / "snapshots" / str(t)
    facts = {}
    for root in [cost, series]:
        probe = root / "verified.json"
        checked = read(probe)
        facts[str(probe)] = digest(probe)
        assert checked.get("until", checked.get("through")) == t
        for file, sha in checked["tables"].items():
            evidence = root / file
            assert digest(evidence) == sha
            facts[str(evidence)] = sha
    chosen = next(
        r for r in table(cost / "timing.csv") if r["账户"] == name and r["执行北京时间"] == bjt(FIRST)
    )
    assert chosen["判断来源"] == "历史核对" and chosen["原警告"] == "1"
    original_age = FIRST - int(chosen["原信号行情截止秒"])
    until = FIRST - int(chosen["采样时刻毫秒"]) / 1000
    after = int(chosen["最迟成交盘口距整点毫秒"]) / 1000
    book_delay = int(chosen["执行盘口时间差上界毫秒"])
    earlier = float(chosen["提前估值损益"])
    now = float(chosen["整点前估值损益"])
    assert earlier < 0 < now and original_age == 3600 and 780 <= until <= 1020
    match = next(
        r
        for r in table(cost / "effects.csv")
        if r["账户"] == name and r["执行北京时间"] == bjt(FIRST) and r["结束北京时间"] == bjt(t)
    )
    assert match["判断来源"] == "历史核对" and match["可执行"] == "1"
    text = f"原信号与18时相隔{original_age // 60}分钟。约提前{until / 60:.1f}分钟，市场有{chosen['提前反向数']}个合约上涨，主账户较17时中间价损益{earlier:+.3f} USDT。整点前中间价损益变为{now:+.3f} USDT。最后一份相关成交盘口在整点后{after:.3f}秒取得，接收时刻与盘口事件时刻最大差{book_delay}毫秒。"
    live = table(cost / "effects.csv")
    screened = [row for row in live if row["判断来源"] == "事前复核" and row["小时"] == "1"]
    if screened:
        triggers = sum(int(row["原警告"]) for row in screened)
        changed = sum(int(row["处理有变"]) for row in screened if row["处理有变"])
        text += f"后续事前观察按策略和小时统计，{len(screened)}项中有{triggers}项减仓警告，双条件复核改变了{changed}项处理。"
    after_correction = float(match["相对直接增量"])
    text += f"若回看18时再要求市场和持仓同时逆向，净收益相对直接减半变化{after_correction:+.3f} USDT。18时的额外确认条件在事后提出。"
    groups = [
        row for row in table(series / "summary.csv") if row["策略"] == name and row["区段"] == "事前封存"
    ]
    baseline = next(r for r in groups if r["版本"] == "0")
    halved = next(r for r in groups if r["版本"] == "1")
    if not int(baseline["估值缺口数"]) and not int(halved["估值缺口数"]):
        text += f"计入每小时约三次额外盘口后，持有与单次减仓的观测回撤分别为{float(baseline['观测回撤']):.3f}%和{float(halved['观测回撤']):.3f}%。"
    return text, facts


def historical_alerts():
    summary = ROOT / "late-signals/summary.csv"
    record = ROOT / "late-signals/review.json"
    proof = read(record)
    assert proof["tables"]["summary.csv"] == digest(summary)
    ref = {str(p): digest(p) for p in [record, summary]}
    anchors = table(summary)
    outputs = []
    for name, title in (("ridge-short", "岭回归空头"), ("regime-half", "反弹减半")):
        rows = {
            int(r["版本"]): float(r["每小时"])
            for r in anchors
            if r["情景"] == "regular" and r["策略"] == name
        }
        raw, once, checked = rows[0], rows[1], rows[4]
        assert raw > checked > once
        outputs.append(
            f"{title}的原计划、直接减半和两项条件同时确认后减半分别为{raw:+.4f}、{once:+.4f}、{checked:+.4f} USDT/小时。"
        )
    return "另核对2023年至2026年12月24日的固定本金历史路径，各账户10000 USDT，采用常规成本。" + "".join(
        outputs
    ), ref


def analyze(t):
    control, proposals, market, active, unique, matched = setup()
    design = control["design"]
    elapsed = (t - FIRST) // 3600
    assert t == FIRST + elapsed * 3600 and elapsed in design["intervals"]
    inputs = {str(RULE): KEY, **control["sources"]}
    folder = FOLDER / str(t)
    record = folder / "verified.json"
    registration = read(record)
    assert registration["through"] == t and registration["forecast_since"] == FIRST
    inputs[str(record)] = digest(record)
    inputs.update(registration["source"])
    for name, v in registration["tables"].items():
        inputs[str(folder / name)] = v
    assert all(digest(Path(k)) == v for k, v in inputs.items())
    summary = [
        r
        for r in table(folder / "comparisons.csv")
        if r["起点北京时间"] == bjt(FIRST) and r["终点北京时间"] == bjt(t)
    ]
    assert len(summary) == 90
    leader = design["primary"]
    selections = [r for r in summary if r["策略"] == leader]
    choices = {(int(r["版本"]), int(r["对照"])): r for r in selections}
    raw = choices[1, 0]
    delta = float(raw["净收益增量"])
    rate = float(raw["每小时增量"])
    dd = float(raw["回撤变化"])
    assert abs(delta - rate * elapsed) < 1.0e-6
    effect = float(raw["中间价影响"])
    fee = math.fsum(float(raw[k]) for k in ["手续费影响", "价差滑点影响", "资金费影响", "平仓成本影响"])
    assert abs(delta - effect - fee) < 1e-6
    price = {}
    for point in (FIRST, t):
        f = BOOK / f"events/{point}/market.json"
        assert digest(f) == inputs[str(f)]
        price[point] = {k: midpoint(v) for k, v in read(f)["before"].items()}
    change = {s: price[t][s] / value - 1.0 for s, value in price[FIRST].items()}
    current = proposals[leader, 0]["before"]
    assert all(v <= 0 for v in current.values()) and any(v < 0 for v in current.values())
    weights = {s: abs(q) * price[FIRST][s] for s, q in current.items()}
    average = math.fsum(change.values()) / len(change)
    selected = math.fsum(change[s] * weights[s] for s in current) / math.fsum(weights.values())
    scope = "四小时主复核" if elapsed == 4 else "首小时观察"
    if delta > 1.0e-7 and dd <= 1.0e-8:
        verdict = "单次减仓增加净收益且回撤没有上升"
    elif delta > 1.0e-7:
        verdict = "单次减仓增加净收益并扩大回撤"
    else:
        verdict = "单次减仓没有增加净收益"
    direct = choices[2, 1]
    remembered = float(direct["净收益增量"])
    if not int(direct["持仓差异小时"]):
        assert abs(remembered) < 1.0e-6
    repetition = float(choices[3, 2]["净收益增量"])
    restored = float(choices[4, 2]["净收益增量"])
    score = {r["策略"]: r for r in summary if r["版本"] == "1" and r["对照"] == "0" and r["策略"] in active}
    subset = sum(float(score[s]["净收益增量"]) > 1.0e-7 for s in matched)
    count = sum(float(score[s]["净收益增量"]) > 1.0e-7 for s in active)
    other = float(score[design["companion"]]["净收益增量"])
    note = f"{scope}，20个合约等权变动{average:+.3%}，按岭回归空头原持仓加权的合约价格变动{selected:+.3%}。单次减仓的中间价影响{effect:+.3f}，费用、资金费及平仓成本变化合计{fee:+.3f}，净增量{delta:+.3f} USDT，每小时{rate:+.3f} USDT，回撤变化{dd:+.4f}个百分点。"
    note += f"在同一次减仓规则上加经验筛选，净收益变化{remembered:+.3f} USDT。以加入经验的版本为对照，允许重复减仓变化{repetition:+.3f}，信号结束后恢复变化{restored:+.3f} USDT。"
    note += f"10个触发账户有{unique}种原持仓，{count}个账户在单次减仓版本中收益更高。干预前持仓一致的{len(matched)}个账户中有{subset}个改善。反弹减半的净增量为{other:+.3f} USDT。"
    if effect > 0 and delta <= 0:
        lesson = "减仓的价格收益被执行与持仓成本抵消。下次需要先估计当前减仓及后续恢复的总成本。"
    elif selected <= 0 and average > 0:
        lesson = "大盘上涨而持仓合约加权下跌。下次增加对已持有合约的价格和成交方向核查。"
    elif selected <= 0:
        lesson = "持仓合约在信号触发后未延续上涨。需复核从行情截止到执行之间的变动与反转时点。"
    else:
        lesson = (
            "原空头合约加权价格继续上涨。区分减少方向敞口与换仓的收益，后续复核风险消退时恢复仓位的代价。"
        )
    if not int(direct["持仓差异小时"]):
        lesson += "引用历史与关闭历史的仓位相同，本次收益不归因于检索。"
    if elapsed == 1:
        lesson += "四小时评价到22时结束。"
    timing, evidence = review_time(t, leader)
    note += timing
    inputs.update(evidence)
    previous, facts = historical_alerts()
    note += previous
    lesson += "历史对照中，成交前再检查能减轻直接减半带来的损失，但全程收益仍低于维持原计划。比较规则时继续保留不干预对照。"
    inputs.update(facts)
    observation = market["plans"]["forward." + leader]
    return dict(
        end=t,
        evidence=inputs,
        items=[
            dict(
                id=f"opposing-momentum-{FIRST}",
                kind="事前登记的五种连续模拟",
                asset="岭回归空头",
                begin=FIRST,
                cut=observation["scene"]["cutoff"],
                issue=control["issued_ms"],
                issuance="在90份事前决策核对后确定主账户和中间观察点",
                issuance_sha=KEY,
                subject="上涨扩散时空头仓位与恢复时点",
                reason=design["event"] + observation["reason"],
                action="主对照缩减当前仓位一半，在同一调仓周期内不重复减仓。同时核对带历史、允许重复及恢复持仓的独立版本。",
                risk=design["alternative"],
                check=design["criteria"],
                result=scope + "，" + verdict,
                value=delta,
                judgement=bool(selected > 0),
                revision=scope + "，" + verdict,
                after=note,
                lesson=lesson,
                other=selections,
                transfer=design["when"],
                limit=design["signal"],
            )
        ],
    )


def main(t):
    archive(f"contrary-{t}", analyze(t), Path(__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
