from __future__ import annotations
from collections import Counter
from pathlib import Path
from family_report import ROOT
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.trader_view import prepare, assess, input_packet, ACTIONS
from decision_clock import SOURCE, DESK, write_table

DESIGN = ROOT / "return-warning.json"
KEY = "90bd9efe0dc34e0723bb0a0a9914656f80fe14246a07c1b73cff4c261e9898e8"
DIR = DESK / "warning-review"
PRIOR = DESK / "continuous-review"
SPEC = read(DESIGN)["design"]
A = SPEC["event"]
B = SPEC["resume"]


def restore():
    check = read(DESIGN)
    assert digest(DESIGN) == KEY and all(digest(Path(k)) == v for k, v in check["sources"].items())
    signed = {t: read(PRIOR / f"issued/{t}.json") for t in [A, B]}
    assert signed[A]["published"] < A * 1000 < signed[B]["published"] < check["issued_ms"] < B * 1000
    saved = {t: read(DESK / f"plans/{t}.json") for t in (A, B)}
    rows = {(t, k["account"]): k for t in signed for k in signed[t]["decisions"] if k["version"] == 4}
    ids = [uid for t, uid in rows if t == A and rows[t, uid]["action"] == "half"]
    assert len(ids) == 10 and all(rows[B, k]["action"] == "recover" for k in ids)
    sources = {}
    observations = []
    summary = []
    for label in ids:
        model = SOURCE / label / "model.json"
        sources[str(model)] = digest(model)
        profile = read(model)
        results = {}
        for prices, positions in ((A, A), (B, A), (A, B), (B, B)):
            f = SOURCE / f"events/{prices}/decision.json"
            order = read(f)
            sources[str(f)] = digest(f)
            packet = input_packet(
                dict(**order, allocation=order["targets"][label]),
                True,
                profile["capital"],
                order["issued_ms"] // 1000,
                "原始决策",
            )
            assert not packet["scheduled"]
            quantities = rows[positions, label]
            uid = "forward." + label
            scene = prepare(
                uid,
                digest(model),
                packet,
                quantities["before"],
                quantities["prior_fill_count"],
                saved[prices]["market"],
                "liquid",
                profile["scenario"]["costs"],
            )
            title, action, reason, _ = assess(scene)
            if prices == positions:
                assert action == rows[prices, label]["initial"] and title == rows[prices, label]["reason"]
            warning = action in ("half", "exit")
            results[prices, positions] = (bool(warning), scene)
            observations.append(
                [
                    label,
                    prices,
                    positions,
                    int(prices == positions),
                    scene.net,
                    scene.gross,
                    scene.impulse,
                    scene.pressure,
                    scene.breadth_short,
                    scene.ratio,
                    title,
                    ACTIONS[action],
                    int(warning),
                    reason,
                ]
            )
        initial = results[A, A]
        current = results[B, B]
        assert initial[0] and not current[0]
        outside = not results[B, A][0]
        inside = not results[A, B][0]
        if outside and inside:
            why = "单独改变行情或数量都能解除"
        elif outside:
            why = "仅行情变化足以解除"
        elif inside:
            why = "仅持仓缩小足以解除"
        else:
            why = "两者共同变化后解除"
        compare = next(v for v in signed[B]["decisions"] if v["account"] == label and v["version"] == 2)
        prior_equal = compare["before"] == rows[B, label]["before"]
        summary.append(
            [
                label,
                why,
                int(outside),
                int(inside),
                int(prior_equal),
                initial[1].net,
                results[B, A][1].net,
                results[A, B][1].net,
                current[1].net,
            ]
        )
    DIR.mkdir(exist_ok=True, parents=True)
    files = dict(
        [
            write_table(
                DIR,
                "four-tests",
                "策略 行情时点 持仓时点 原组合 净敞口占本金 持仓占本金 市场六小时动量 主动成交差 六小时上涨份额 波动比 状态 风险判断 保留警告 原因",
                observations,
            ),
            write_table(
                DIR,
                "reasons",
                "策略 解除来源 行情单独足够 数量单独足够 恢复前仓位一致 原净敞口 仅改变行情 仅改变数量 最新净敞口",
                summary,
            ),
        ]
    )
    frozen(
        DIR / "proof.json",
        dict(
            design=KEY,
            program=digest(Path(__file__)),
            sources=sources,
            tables=files,
            condition=dict(Counter(r[1] for r in summary)),
            matching=sum(r[4] for r in summary),
        ),
    )
    print(len(observations), Counter(r[1] for r in summary))
    print(next(r for r in summary if r[0] == SPEC["lead"]))


if __name__ == "__main__":
    restore()
